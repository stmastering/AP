use serde::{Deserialize, Serialize};
pub const RECIPE_FORMAT_VERSION: u32 = 2;

/// Non-destructive develop settings shared by native recipes and imported XMP presets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EditState {
    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub temperature: f32,
    pub tint: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub vibrance: f32,
    pub saturation: f32,
    pub sharpening: f32,
    pub noise_reduction: f32,
    pub color_noise_reduction: f32,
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
