use serde::{Deserialize, Serialize};
pub const RECIPE_FORMAT_VERSION: u32 = 2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToneCurves {
    pub master: Vec<[f32; 2]>,
    pub red: Vec<[f32; 2]>,
    pub green: Vec<[f32; 2]>,
    pub blue: Vec<[f32; 2]>,
}
impl Default for ToneCurves {
    fn default() -> Self {
        let identity = vec![[0.0, 0.0], [1.0, 1.0]];
        Self { master: identity.clone(), red: identity.clone(), green: identity.clone(), blue: identity }
    }
}

/// Non-destructive develop settings shared by native recipes and imported XMP presets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EditState {
    pub tone_curves: ToneCurves,
    pub exposure_ev: f32,
    /// Global hue rotation in degrees, matching the develop panel's -180..180 range.
    pub hue: f32,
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

// Lightroom's neutral white-balance baseline is 6500 K. A derived f32
// default would be 0 K, which is outside the UI range and applies a strong
// unintended blue cast to every newly opened image.
impl Default for EditState {
    fn default() -> Self {
        Self {
            tone_curves: ToneCurves::default(),
            exposure_ev: 0.0,
            hue: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            temperature: 6500.0,
            tint: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            sharpening: 0.0,
            noise_reduction: 0.0,
            color_noise_reduction: 0.0,
            lut_intensity: 0.0,
            skin_smoothing: 0.0,
            blemish_removal: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe { pub format_version: u32, pub edits: EditState }
impl Default for Recipe {
    fn default() -> Self {
        Self { format_version: RECIPE_FORMAT_VERSION, edits: EditState::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_recipe_is_neutral_and_uses_valid_white_balance() {
        let edits = EditState::default();
        assert_eq!(edits.temperature, 6500.0);
        assert_eq!(edits.tone_curves, ToneCurves::default());
        assert_eq!(edits.exposure_ev, 0.0);
        assert_eq!(edits.hue, 0.0);
        assert_eq!(edits.tint, 0.0);
        assert_eq!(edits.saturation, 0.0);
    }

    #[test]
    fn older_recipe_without_temperature_uses_neutral_white_balance() {
        let recipe: Recipe = serde_json::from_str(r#"{"format_version":1,"edits":{"exposure_ev":0.5}}"#).unwrap();
        assert_eq!(recipe.edits.temperature, 6500.0);
        assert_eq!(recipe.edits.exposure_ev, 0.5);
        assert_eq!(recipe.edits.hue, 0.0);
        assert_eq!(recipe.edits.tone_curves, ToneCurves::default());
    }
}
