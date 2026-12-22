//! RAW decoding and linear development through the pinned `rawler` engine used by RapidRAW.
use crate::{RawDecoder, RawError, RawOutputProfile};
use humanpro_imaging::PixelBuffer;
use rawler::{decoders::RawDecodeParams, rawimage::RawImageData, rawsource::RawSource};
use std::path::Path;

#[derive(Debug, Default, Clone, Copy)]
pub struct RawlerDecoder;

impl RawDecoder for RawlerDecoder {
    fn decode(&self, path: &Path, _profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
        let source = RawSource::new(path)
            .map_err(|error| RawError::Decode(format!("Could not open RAW file: {error}")))?;
        let decoder = rawler::get_decoder(&source)
            .map_err(|error| RawError::Decode(error.to_string()))?;
        let raw = decoder
            .raw_image(&source, &RawDecodeParams::default(), false)
            .map_err(|error| RawError::Decode(error.to_string()))?;

        // Rawler's linearize pipeline applies DNG opcodes, black/white scaling,
        // camera white balance, active-area crop and its sensor-specific demosaic
        // (including RCD for Bayer and Markesteijn for X-Trans where supported).
        let developed = raw.linearize()
            .map_err(|error| RawError::Decode(format!("RAW development failed: {error}")))?;
        let (width, height, channels) = (developed.width, developed.height, developed.cpp);
        if width == 0 || height == 0 || !matches!(channels, 1 | 3 | 4) {
            return Err(RawError::Decode(format!(
                "Unsupported developed RAW layout: {width}x{height}, {channels} channels"
            )));
        }
        let expected = width.checked_mul(height).and_then(|n| n.checked_mul(channels))
            .ok_or_else(|| RawError::Decode("Developed RAW dimensions overflow".into()))?;
        let samples: Vec<f32> = match &developed.data {
            RawImageData::Float(values) if values.len() == expected => values.clone(),
            RawImageData::Integer(values) if values.len() == expected => values.iter().map(|v| *v as f32 / 65535.0).collect(),
            _ => return Err(RawError::Decode("Rawler returned an unexpected developed sample layout".into())),
        };
        let output_len = width.checked_mul(height).and_then(|n| n.checked_mul(3))
            .ok_or_else(|| RawError::Decode("RGB output dimensions overflow".into()))?;
        let mut rgb = Vec::with_capacity(output_len);
        for pixel in samples.chunks_exact(channels) {
            let values = if channels == 1 { [pixel[0]; 3] } else { [pixel[0], pixel[1], pixel[2]] };
            for value in values {
                // Rawler's linear develop output is scene-linear. Convert to sRGB
                // for the existing 8-bit preview/export boundary.
                let value = value.max(0.0);
                let srgb = if value <= 0.0031308 { 12.92 * value } else { 1.055 * value.powf(1.0 / 2.4) - 0.055 };
                rgb.push((srgb.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        PixelBuffer::new(
            u32::try_from(width).map_err(|_| RawError::Decode("RAW width exceeds supported range".into()))?,
            u32::try_from(height).map_err(|_| RawError::Decode("RAW height exceeds supported range".into()))?,
            3,
            rgb,
        ).map_err(|error| RawError::Decode(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_real_raw_fixture_when_ci_path_is_set() {
        let Ok(path) = std::env::var("HUMANPRO_RAW_TEST_IMAGE") else { return; };
        let image = RawlerDecoder.decode(Path::new(&path), RawOutputProfile::Srgb)
            .expect("rawler should decode and develop the CI RAW fixture");
        assert!(image.width > 0 && image.height > 0);
        assert_eq!(image.channels, 3);
        assert_eq!(image.data.len(), image.width as usize * image.height as usize * 3);
    }

    #[test]
    fn decodes_nef_sensor_image_not_only_its_embedded_preview() {
        let Ok(path) = std::env::var("HUMANPRO_RAW_NEF_THUMBNAIL_TEST_IMAGE") else { return; };
        let source = RawSource::new(Path::new(&path)).expect("open NEF fixture");
        let decoder = rawler::get_decoder(&source).expect("identify NEF fixture");
        let params = RawDecodeParams::default();
        let preview = decoder.preview_image(&source, &params).ok().flatten();
        let image = RawlerDecoder.decode(Path::new(&path), RawOutputProfile::Srgb)
            .expect("rawler should decode Nikon NEF sensor data");
        if let Some(preview) = preview {
            assert!(image.width > preview.width() || image.height > preview.height(),
                "NEF output should use sensor resolution ({}x{}), not embedded preview ({}x{})",
                image.width, image.height, preview.width(), preview.height());
        }
        assert_eq!(image.channels, 3);
    }
}
