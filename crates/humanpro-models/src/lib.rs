//! Offline model asset resolution and SHA-256 verification.
//! No model downloads are performed by this crate.
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::Write,
    sync::Mutex,
    env,
    fmt::Write as FmtWrite,
    fs::File,
    io::{Read, BufReader},
    path::{Path, PathBuf},
};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelAssetId {
    FaceLandmarker,
    FaceParsing,
    AbpnSmooth,
    AbpnBlemish,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelAssetSpec {
    pub id: ModelAssetId,
    pub filename: &'static str,
    pub source: &'static str,
    pub gzip: bool,
    pub sha256: &'static str,
    pub max_bytes: u64,
    pub signature: Option<&'static [u8]>,
}

pub const MODEL_ASSETS: [ModelAssetSpec; 4] = [
    ModelAssetSpec {
        id: ModelAssetId::FaceLandmarker,
        filename: "face_landmarker.task",
        source: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        gzip: false,
        sha256: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        max_bytes: 30 * 1024 * 1024,
        signature: Some(b"PK"),
    },
    ModelAssetSpec {
        id: ModelAssetId::FaceParsing,
        filename: "resnet18_v2.onnx",
        source: "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx",
        gzip: false,
        sha256: "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
        max_bytes: 60 * 1024 * 1024,
        signature: None,
    },
    ModelAssetSpec {
        id: ModelAssetId::AbpnSmooth,
        filename: "skin-smooth-512-gpu.tflite",
        source: "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-smooth-512-gpu.tflite.gz",
        gzip: true,
        sha256: "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
        max_bytes: 100 * 1024 * 1024,
        signature: Some(b"TFL3"),
    },
    ModelAssetSpec {
        id: ModelAssetId::AbpnBlemish,
        filename: "skin-blemish-768-gpu.tflite",
        source: "https://huggingface.co/ellyxeo/skin-retouch-gpu/resolve/main/skin-blemish-768-gpu.tflite.gz",
        gzip: true,
        sha256: "8dce541ec9c75fec40e85433832b4c781b9b7d7f23dfcbc93635bd222fdccfc5",
        max_bytes: 100 * 1024 * 1024,
        signature: Some(b"TFL3"),
    },
];

#[derive(Debug, Error)]
pub enum ModelBundleError {
    #[error("model asset {asset:?} is missing; searched: {searched:?}")]
    Missing { asset: ModelAssetId, searched: Vec<PathBuf> },
    #[error("model asset {asset:?} at {path} is invalid: {reason}")]
    Invalid { asset: ModelAssetId, path: PathBuf, reason: String },
    #[error("could not inspect model asset {path}: {source}")]
    Io { path: PathBuf, #[source] source: std::io::Error },
}

#[derive(Debug, Clone)]
pub struct ModelBundle {
    paths: HashMap<ModelAssetId, PathBuf>,
}

impl ModelBundle {
    /// Resolve all four production models from local portable bundle locations.
    /// HUMANPRO_MODEL_DIR takes priority; no network access or file creation occurs.
    pub fn discover() -> Result<Self, ModelBundleError> {
        let mut roots = Vec::new();
        if let Some(path) = env::var_os("HUMANPRO_MODEL_DIR") {
            roots.push(PathBuf::from(path));
        }
        if let Ok(exe) = env::current_exe()
            && let Some(dir) = exe.parent()
        {
            roots.push(dir.join("models"));
            roots.push(dir.join("_internal").join("models"));
        }
        let source_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        roots.push(source_root);
        Self::from_roots(&roots)
    }

    /// Download missing models and verify SHA-256 before atomic installation.
    pub fn ensure_downloaded(directory: impl AsRef<Path>) -> Result<Self, ModelBundleError> {
        static DOWNLOAD_LOCK: Mutex<()> = Mutex::new(());
        let _guard = DOWNLOAD_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let directory = directory.as_ref();
        std::fs::create_dir_all(directory).map_err(|source| ModelBundleError::Io { path: directory.to_path_buf(), source })?;
        for spec in MODEL_ASSETS {
            let target = directory.join(spec.filename);
            if target.is_file() && verify_asset(&target, &spec).is_ok() { continue; }
            let temp = directory.join(format!(".{}.{}.download", spec.filename, std::process::id()));
            let result = (|| -> Result<(), String> {
                let agent = ureq::AgentBuilder::new()
                    .timeout_connect(std::time::Duration::from_secs(20))
                    .timeout_read(std::time::Duration::from_secs(60))
                    .timeout_write(std::time::Duration::from_secs(60))
                    .build();
                let response = agent.get(spec.source).call().map_err(|e| e.to_string())?;
                let reader = response.into_reader();
                let mut output = File::create(&temp).map_err(|e| e.to_string())?;
                // Limit the decoded stream, so a gzip bomb or oversized
                // response cannot consume unbounded disk space before hashing.
                if spec.gzip {
                    let decoder = flate2::read::GzDecoder::new(reader);
                    let mut bounded = decoder.take(spec.max_bytes.saturating_add(1));
                    std::io::copy(&mut bounded, &mut output).map_err(|e| e.to_string())?;
                } else {
                    let mut bounded = reader.take(spec.max_bytes.saturating_add(1));
                    std::io::copy(&mut bounded, &mut output).map_err(|e| e.to_string())?;
                }
                output.flush().map_err(|e| e.to_string())?;
                drop(output);
                verify_asset(&temp, &spec)?;
                install_verified_file(&temp, &target)?;
                Ok(())
            })();
            if let Err(reason) = result {
                let _ = std::fs::remove_file(&temp);
                return Err(ModelBundleError::Invalid { asset: spec.id, path: temp, reason });
            }
        }
        Self::from_directory(directory)
    }

    /// Download models into the standard per-user cache on first launch.
    pub fn ensure_user_cache() -> Result<Self, ModelBundleError> {
        let base = env::var_os("LOCALAPPDATA").or_else(|| env::var_os("APPDATA"))
            .map(PathBuf::from).unwrap_or_else(env::temp_dir);
        Self::ensure_downloaded(base.join("HumanPro").join("models"))
    }

    pub fn from_directory(directory: impl AsRef<Path>) -> Result<Self, ModelBundleError> {
        Self::from_roots(&[directory.as_ref().to_path_buf()])
    }

    pub fn from_roots(roots: &[PathBuf]) -> Result<Self, ModelBundleError> {
        let mut paths = HashMap::new();
        for spec in MODEL_ASSETS {
            let mut searched = Vec::new();
            let mut invalid = None;
            for root in roots {
                let path = root.join(spec.filename);
                searched.push(path.clone());
                if !path.is_file() { continue; }
                match verify_asset(&path, &spec) {
                    Ok(()) => {
                        paths.insert(spec.id, path);
                        invalid = None;
                        break;
                    }
                    Err(reason) => invalid = Some((path, reason)),
                }
            }
            if !paths.contains_key(&spec.id) {
                if let Some((path, reason)) = invalid {
                    return Err(ModelBundleError::Invalid { asset: spec.id, path, reason });
                }
                return Err(ModelBundleError::Missing { asset: spec.id, searched });
            }
        }
        Ok(Self { paths })
    }

    pub fn path(&self, id: ModelAssetId) -> &Path {
        self.paths.get(&id).expect("ModelBundle always contains every required asset")
    }

    pub fn paths(&self) -> &HashMap<ModelAssetId, PathBuf> { &self.paths }

    pub fn verify(&self) -> Result<(), ModelBundleError> {
        for spec in MODEL_ASSETS {
            let path = self.path(spec.id);
            verify_asset(path, &spec).map_err(|reason| ModelBundleError::Invalid {
                asset: spec.id, path: path.to_path_buf(), reason,
            })?;
        }
        Ok(())
    }
}

/// Replace an installed model without discarding the previous valid copy on failure.
fn install_verified_file(temp: &Path, target: &Path) -> Result<(), String> {
    static BACKUP_SEQUENCE: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    let backup = if target.exists() {
        let file_name = target.file_name().and_then(|name| name.to_str())
            .ok_or_else(|| format!("invalid model target path: {}", target.display()))?;
        let mut candidate = None;
        for _ in 0..100 {
            let sequence = BACKUP_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = target.with_file_name(format!(
                ".{file_name}.{}.{}.backup", std::process::id(), sequence
            ));
            if !path.exists() {
                candidate = Some(path);
                break;
            }
        }
        let backup = candidate.ok_or_else(|| "could not allocate a unique model backup path".to_string())?;
        std::fs::rename(target, &backup)
            .map_err(|error| format!("could not preserve existing model {}: {error}", target.display()))?;
        Some(backup)
    } else {
        None
    };

    if let Err(install_error) = std::fs::rename(temp, target) {
        if let Some(backup_path) = backup.as_ref() {
            if let Err(restore_error) = std::fs::rename(backup_path, target) {
                return Err(format!(
                    "model installation failed: {install_error}; restoring previous model also failed: {restore_error}; backup remains at {}",
                    backup_path.display()
                ));
            }
        }
        return Err(format!("could not install verified model {}: {install_error}", target.display()));
    }

    if let Some(backup_path) = backup {
        let _ = std::fs::remove_file(backup_path);
    }
    Ok(())
}

pub fn verify_asset(path: &Path, spec: &ModelAssetSpec) -> Result<(), String> {
    let metadata = std::fs::metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() { return Err("not a regular file".into()); }
    if metadata.len() == 0 { return Err("file is empty".into()); }
    if metadata.len() > spec.max_bytes {
        return Err(format!("file size {} exceeds limit {}", metadata.len(), spec.max_bytes));
    }
    if let Some(signature) = spec.signature {
        let mut header = [0u8; 12];
        let count = File::open(path).map_err(|e| e.to_string())?
            .read(&mut header).map_err(|e| e.to_string())?;
        if !header[..count].windows(signature.len()).any(|window| window == signature) {
            return Err("file signature does not match expected model format".into());
        }
    }
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let count = reader.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 { break; }
        hasher.update(&buffer[..count]);
    }
    let actual = hex_digest(&hasher.finalize());
    if !actual.eq_ignore_ascii_case(spec.sha256) {
        return Err(format!("SHA-256 mismatch: expected {}, got {actual}", spec.sha256));
    }
    Ok(())
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes { let _ = write!(&mut output, "{byte:02x}"); }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, time::{SystemTime, UNIX_EPOCH}};

    #[test]
    fn installs_new_model_and_replaces_previous_file() {
        let root = env::temp_dir().join(format!(
            "humanpro-model-install-{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let target = root.join("model.tflite");
        let temp = root.join(".model.tflite.download");
        fs::write(&target, b"old verified model").unwrap();
        fs::write(&temp, b"new verified model").unwrap();

        install_verified_file(&temp, &target).unwrap();

        assert_eq!(fs::read(&target).unwrap(), b"new verified model");
        assert!(!temp.exists());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rejects_empty_or_wrong_signature() {
        let root = env::temp_dir().join(format!(
            "humanpro-models-{}", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("asset.bin");
        fs::write(&path, b"not-a-model").unwrap();
        let spec = ModelAssetSpec {
            id: ModelAssetId::FaceLandmarker, filename: "asset.bin", source: "https://invalid", gzip: false,
            sha256: "00", max_bytes: 1024, signature: Some(b"PK"),
        };
        assert!(verify_asset(&path, &spec).unwrap_err().contains("signature"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn verifies_sha256_and_signature() {
        let root = env::temp_dir().join(format!(
            "humanpro-models-{}", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("asset.bin");
        let bytes = b"PK\x03\x04 model bytes";
        fs::write(&path, bytes).unwrap();
        let digest = hex_digest(&Sha256::digest(bytes));
        let spec = ModelAssetSpec {
            id: ModelAssetId::FaceLandmarker, filename: "asset.bin", source: "https://invalid", gzip: false,
            sha256: Box::leak(digest.into_boxed_str()), max_bytes: 1024, signature: Some(b"PK"),
        };
        assert!(verify_asset(&path, &spec).is_ok());
        fs::remove_dir_all(root).unwrap();
    }
}
