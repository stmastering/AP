use serde::{Deserialize, Serialize};
pub const RECIPE_FORMAT_VERSION: u32 = 1;

/// Neutral placeholders: exact defaults and ranges must be mapped from Python.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EditState {
    pub exposure_ev: f32,
    pub temperature: f32,
    pub tint: f32,
    pub lut_intensity: f32,
    pub skin_smoothing: f32,
    pub blemish_removal: f32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe { pub format_version: u32, pub edits: EditState }
impl Default for Recipe {
    fn default() -> Self {
        Self { format_version: RECIPE_FORMAT_VERSION, edits: EditState::default() }
    }
}
