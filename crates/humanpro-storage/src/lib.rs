//! Versioned recipe persistence with safe upgrades from older formats.
use humanpro_core::{Recipe, RECIPE_FORMAT_VERSION};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("file operation failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("recipe JSON invalid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported recipe version {0}")]
    UnsupportedVersion(u32),
}

pub fn load_recipe(path: &Path) -> Result<Recipe, StorageError> {
    let mut recipe: Recipe = serde_json::from_slice(&fs::read(path)?)?;
    match recipe.format_version {
        // Version 1 used the same edit fields; upgrade it in memory.
        1 | RECIPE_FORMAT_VERSION => {
            recipe.format_version = RECIPE_FORMAT_VERSION;
            Ok(recipe)
        }
        version => Err(StorageError::UnsupportedVersion(version)),
    }
}

pub fn save_recipe(path: &Path, recipe: &Recipe) -> Result<(), StorageError> {
    let mut current = recipe.clone();
    current.format_version = RECIPE_FORMAT_VERSION;
    let bytes = serde_json::to_vec_pretty(&current)?;
    let temp = temporary_path(path);
    let mut file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
    let result = (|| -> Result<(), std::io::Error> {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        // Windows does not replace an existing destination with rename().
        // The temporary file is fully flushed before the previous file is removed.
        if path.exists() {
            fs::remove_file(path)?;
        }
        fs::rename(&temp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result?;
    Ok(())
}

fn temporary_path(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    path.with_file_name(format!(".{name}.{}.{nonce}.tmp", std::process::id()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn test_path() -> PathBuf {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "humanpro-recipe-{}-{}.json",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn loads_and_upgrades_version_one_recipe() {
        let path = test_path();
        fs::write(&path, r#"{"format_version":1,"edits":{"exposure_ev":0.5}}"#).unwrap();
        let recipe = load_recipe(&path).unwrap();
        assert_eq!(recipe.format_version, RECIPE_FORMAT_VERSION);
        assert_eq!(recipe.edits.exposure_ev, 0.5);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn rejects_future_recipe_versions() {
        let path = test_path();
        fs::write(&path, r#"{"format_version":999,"edits":{}}"#).unwrap();
        assert!(matches!(load_recipe(&path), Err(StorageError::UnsupportedVersion(999))));
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn overwrites_an_existing_recipe() {
        let path = test_path();
        fs::write(&path, r#"{"format_version":1,"edits":{"exposure_ev":-2.0}}"#).unwrap();
        let mut recipe = Recipe::default();
        recipe.edits.exposure_ev = 1.25;
        save_recipe(&path, &recipe).unwrap();
        assert_eq!(load_recipe(&path).unwrap().edits.exposure_ev, 1.25);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn saves_using_current_recipe_version_and_round_trips() {
        let path = test_path();
        let recipe = Recipe { format_version: 1, ..Recipe::default() };
        save_recipe(&path, &recipe).unwrap();
        let loaded = load_recipe(&path).unwrap();
        assert_eq!(loaded.format_version, RECIPE_FORMAT_VERSION);
        assert_eq!(loaded.edits, recipe.edits);
        fs::remove_file(path).unwrap();
    }
}
