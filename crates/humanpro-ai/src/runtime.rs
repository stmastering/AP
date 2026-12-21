//! Resolution and validation of the native inference runtimes shipped with HumanPro.
use crate::AiError;
use std::path::{Path, PathBuf};

/// Native x64 runtime files required by the production portrait pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeLibraries {
    pub mediapipe: PathBuf,
    pub onnx_runtime: PathBuf,
    pub litert: PathBuf,
}

impl RuntimeLibraries {
    /// Resolve all runtime DLLs from one directory and fail before initializing any runtime.
    pub fn from_dir(directory: impl AsRef<Path>) -> Result<Self, AiError> {
        let directory = directory.as_ref();
        let paths = Self {
            mediapipe: directory.join("libmediapipe.dll"),
            onnx_runtime: directory.join("onnxruntime.dll"),
            litert: directory.join("libLiteRt.dll"),
        };
        let missing: Vec<_> = [
            ("MediaPipe", &paths.mediapipe),
            ("ONNX Runtime", &paths.onnx_runtime),
            ("LiteRT", &paths.litert),
        ]
        .into_iter()
        .filter(|(_, path)| !path.is_file())
        .map(|(name, path)| format!("{name}: {}", path.display()))
        .collect();

        if !missing.is_empty() {
            return Err(AiError::ModelUnavailable(format!(
                "native AI runtime bundle is incomplete in {}: {}",
                directory.display(),
                missing.join("; ")
            )));
        }
        Ok(paths)
    }

    /// Search an explicit HUMANPRO_RUNTIME_DIR first, then beside the executable.
    /// A runtime subdirectory beside the executable is also supported.
    pub fn discover() -> Result<Self, AiError> {
        let mut candidates = Vec::new();
        if let Some(directory) = std::env::var_os("HUMANPRO_RUNTIME_DIR") {
            candidates.push(PathBuf::from(directory));
        }
        let executable = std::env::current_exe()
            .map_err(|error| AiError::ModelUnavailable(format!("cannot locate application directory: {error}")))?;
        if let Some(directory) = executable.parent() {
            candidates.push(directory.to_path_buf());
            candidates.push(directory.join("runtime"));
        }

        let mut failures = Vec::new();
        for directory in candidates {
            match Self::from_dir(&directory) {
                Ok(paths) => return Ok(paths),
                Err(error) => failures.push(error.to_string()),
            }
        }
        Err(AiError::ModelUnavailable(format!(
            "could not locate a complete native AI runtime bundle; set HUMANPRO_RUNTIME_DIR. {}",
            failures.join(" | ")
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, time::{SystemTime, UNIX_EPOCH}};

    fn test_directory() -> PathBuf {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("humanpro-runtime-test-{}-{nonce}", std::process::id()))
    }

    #[test]
    fn resolves_only_a_complete_runtime_bundle() {
        let directory = test_directory();
        fs::create_dir_all(&directory).unwrap();
        for name in ["libmediapipe.dll", "onnxruntime.dll", "libLiteRt.dll"] {
            fs::write(directory.join(name), b"test fixture").unwrap();
        }
        let resolved = RuntimeLibraries::from_dir(&directory).unwrap();
        assert_eq!(resolved.mediapipe, directory.join("libmediapipe.dll"));
        assert_eq!(resolved.onnx_runtime, directory.join("onnxruntime.dll"));
        assert_eq!(resolved.litert, directory.join("libLiteRt.dll"));
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn reports_missing_runtime_files_before_loading() {
        let directory = test_directory();
        fs::create_dir_all(&directory).unwrap();
        let error = RuntimeLibraries::from_dir(&directory).unwrap_err().to_string();
        assert!(error.contains("libmediapipe.dll"));
        assert!(error.contains("onnxruntime.dll"));
        assert!(error.contains("libLiteRt.dll"));
        fs::remove_dir_all(directory).unwrap();
    }
}
