//! RAW decoding through the same pinned `rawler` engine used by RapidRAW.
use crate::{RawDecoder, RawError, RawOutputProfile};
use humanpro_imaging::PixelBuffer;
use rawler::{
    decoders::RawDecodeParams,
    rawimage::{RawImageData, RawPhotometricInterpretation},
    rawsource::RawSource,
};
use std::path::Path;

#[derive(Debug, Default, Clone, Copy)]
pub struct RawlerDecoder;

impl RawDecoder for RawlerDecoder {
    fn decode(&self, path: &Path, _profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
        let source = RawSource::new(path)
            .map_err(|error| RawError::Decode(format!("Could not open RAW file: {error}")))?;
        let decoder = rawler::get_decoder(&source)
            .map_err(|error| RawError::Decode(error.to_string()))?;
        let mut raw = decoder
            .raw_image(&source, &RawDecodeParams::default(), false)
            .map_err(|error| RawError::Decode(error.to_string()))?;

        raw.apply_scaling()
            .map_err(|error| RawError::Decode(format!("RAW linearization/scaling failed: {error}")))?;

        let crop = raw.crop_area.or(raw.active_area);
        let (x0, y0, width, height) = crop
            .map(|area| (area.p.x, area.p.y, area.d.w, area.d.h))
            .unwrap_or((0, 0, raw.width, raw.height));
        if width == 0 || height == 0 {
            return Err(RawError::Decode("RAW decoder returned an empty active image".into()));
        }
        let count = raw.width.checked_mul(raw.height)
            .and_then(|n| n.checked_mul(raw.cpp))
            .ok_or_else(|| RawError::Decode("RAW dimensions overflow".into()))?;
        let samples: Vec<f32> = match &raw.data {
            RawImageData::Float(values) if values.len() == count => values.clone(),
            RawImageData::Integer(values) if values.len() == count => values.iter().map(|v| *v as f32 / 65535.0).collect(),
            _ => return Err(RawError::Decode("RAW decoder returned an unexpected sample layout".into())),
        };

        let mut rgb = vec![0u8; width.checked_mul(height).and_then(|n| n.checked_mul(3))
            .ok_or_else(|| RawError::Decode("RGB output dimensions overflow".into()))?];

        match &raw.photometric {
            RawPhotometricInterpretation::Cfa(config) if raw.cpp == 1 => {
                let mut channel_at = vec![0usize; raw.width * raw.height];
                for y in 0..raw.height {
                    for x in 0..raw.width {
                        let plane = config.cfa.color_at(y, x);
                        let color = config.colors.colors.get(plane)
                            .ok_or_else(|| RawError::Decode("Invalid CFA plane mapping".into()))?;
                        let channel = *color as usize;
                        if channel > 2 {
                            return Err(RawError::Decode("Unsupported non-RGB CFA pattern".into()));
                        }
                        channel_at[y * raw.width + x] = channel;
                    }
                }
                let wb = raw.wb_coeffs;
                for oy in 0..height {
                    let y = y0 + oy;
                    for ox in 0..width {
                        let x = x0 + ox;
                        let out = (oy * width + ox) * 3;
                        for channel in 0..3 {
                            let mut weighted = 0.0f32;
                            let mut weights = 0.0f32;
                            let y_start = y.saturating_sub(3);
                            let y_end = (y + 3).min(raw.height.saturating_sub(1));
                            let x_start = x.saturating_sub(3);
                            let x_end = (x + 3).min(raw.width.saturating_sub(1));
                            for sy in y_start..=y_end {
                                for sx in x_start..=x_end {
                                    if channel_at[sy * raw.width + sx] != channel { continue; }
                                    let dx = sx as f32 - x as f32;
                                    let dy = sy as f32 - y as f32;
                                    let distance = dx * dx + dy * dy;
                                    let weight = if distance == 0.0 { 1.0e6 } else { 1.0 / distance };
                                    weighted += samples[sy * raw.width + sx] * weight;
                                    weights += weight;
                                }
                            }
                            let linear = if weights > 0.0 { weighted / weights } else { 0.0 };
                            let balanced = (linear * wb[channel].max(0.0001)).max(0.0);
                            let srgb = if balanced <= 0.0031308 { 12.92 * balanced } else { 1.055 * balanced.powf(1.0 / 2.4) - 0.055 };
                            rgb[out + channel] = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                }
            }
            RawPhotometricInterpretation::LinearRaw | RawPhotometricInterpretation::BlackIsZero if raw.cpp >= 3 => {
                for oy in 0..height {
                    for ox in 0..width {
                        let src = ((y0 + oy) * raw.width + x0 + ox) * raw.cpp;
                        let dst = (oy * width + ox) * 3;
                        for channel in 0..3 {
                            let value = samples[src + channel].clamp(0.0, 1.0);
                            let srgb = if value <= 0.0031308 { 12.92 * value } else { 1.055 * value.powf(1.0 / 2.4) - 0.055 };
                            rgb[dst + channel] = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                }
            }
            _ => return Err(RawError::Decode("Unsupported RAW photometric layout".into())),
        }

        let width = u32::try_from(width).map_err(|_| RawError::Decode("RAW width exceeds supported range".into()))?;
        let height = u32::try_from(height).map_err(|_| RawError::Decode("RAW height exceeds supported range".into()))?;
        PixelBuffer::new(width, height, 3, rgb).map_err(|error| RawError::Decode(error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_real_raw_fixture_when_ci_path_is_set() {
        let Ok(path) = std::env::var("HUMANPRO_RAW_TEST_IMAGE") else { return; };
        let image = RawlerDecoder.decode(Path::new(&path), RawOutputProfile::Srgb)
            .expect("rawler should decode the CI RAW fixture");
        assert!(image.width > 0 && image.height > 0);
        assert_eq!(image.channels, 3);
        assert_eq!(image.data.len(), image.width as usize * image.height as usize * 3);
    }

    #[test]
    fn decodes_nef_sensor_image_when_ci_path_is_set() {
        let Ok(path) = std::env::var("HUMANPRO_RAW_NEF_THUMBNAIL_TEST_IMAGE") else { return; };
        let image = RawlerDecoder.decode(Path::new(&path), RawOutputProfile::Srgb)
            .expect("rawler should decode Nikon NEF sensor data");
        assert!(image.width > 0 && image.height > 0);
        assert_eq!(image.channels, 3);
    }
}
