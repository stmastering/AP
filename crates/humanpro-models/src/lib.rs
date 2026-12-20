//! Offline model asset resolution and SHA-256 verification.
//! No model downloads are performed by this crate.
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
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
    pub sha256: &'static str,
    pub max_bytes: u64,
    pub signature: Option<&'static [u8]>,
}

pub const MODEL_ASSETS: [ModelAssetSpec; 4] = [
    ModelAssetSpec {
        id: ModelAssetId::FaceLandmarker,
        filename: "face_landmarker.task",
        sha256: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        max_bytes: 30 * 1024 * 1024,
        signature: Some(b"PK"),
    },
    ModelAssetSpec {
        id: ModelAssetId::FaceParsing,
        filename: "resnet18_v2.onnx",
        sha256: "e2be78c67f667d59d2ab4a21071b00954824c4c3b329dd92593afd319dd70a16",
        max_bytes: 60 * 1024 * 1024,
        signature: None,
    },
    ModelAssetSpec {
        id: ModelAssetId::AbpnSmooth,
        filename: "skin-smooth-512-gpu.tflite",
        sha256: "c50b14b594f5136bccbf35ff11ea20c075f681ad4d088ecbc24466cdab52b043",
        max_bytes: 100 * 1024 * 1024,
        signature: Some(b"TFL3"),
    },
    ModelAssetSpec {
        id: ModelAssetId::AbpnBlemish,
        filename: "skin-blemish-768-gpu.tflite",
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
        if let Ok(exe) = env::current_exe() {
            if let Some(dir) = exe.parent() {
                roots.push(dir.join("models"));
                roots.push(dir.join("_internal").join("models"));
            }
        }
        let source_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
        roots.push(source_root);
        Self::from_roots(&roots)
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
    fn rejects_empty_or_wrong_signature() {
        let root = env::temp_dir().join(format!(
            "humanpro-models-{}", SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        let path = root.join("asset.bin");
        fs::write(&path, b"not-a-model").unwrap();
        let spec = ModelAssetSpec {
            id: ModelAssetId::FaceLandmarker, filename: "asset.bin",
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
            id: ModelAssetId::FaceLandmarker, filename: "asset.bin",
            sha256: Box::leak(digest.into_boxed_str()), max_bytes: 1024, signature: Some(b"PK"),
        };
        assert!(verify_asset(&path, &spec).is_ok());
        fs::remove_dir_all(root).unwrap();
    }
}
