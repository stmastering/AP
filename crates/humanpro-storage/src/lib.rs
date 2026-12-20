//! Recipe persistence boundary.
use humanpro_core::Recipe;
use std::path::Path;
use thiserror::Error;
#[derive(Debug, Error)]
pub enum StorageError {
    #[error("file operation failed: {0}")] Io(#[from] std::io::Error),
    #[error("recipe JSON invalid: {0}")] Json(#[from] serde_json::Error),
    #[error("unsupported recipe version {0}")] UnsupportedVersion(u32),
}
pub fn load_recipe(path: &Path) -> Result<Recipe, StorageError> {
    let recipe: Recipe = serde_json::from_slice(&std::fs::read(path)?)?;
    if recipe.format_version != humanpro_core::RECIPE_FORMAT_VERSION {
        return Err(StorageError::UnsupportedVersion(recipe.format_version));
    }
    Ok(recipe)
}
pub fn save_recipe(path: &Path, recipe: &Recipe) -> Result<(), StorageError> {
    std::fs::write(path, serde_json::to_vec_pretty(recipe)?)?;
    Ok(())
}
