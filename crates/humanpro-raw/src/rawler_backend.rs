//! RAW decoding and linear development through the pinned `rawler` engine used by RapidRAW.
use crate::{RawDecoder, RawError, RawOutputProfile};
use humanpro_imaging::{LinearPixelBuffer, PixelBuffer};
use rawler::{
    decoders::RawDecodeParams,
    imgop::{
        color::OutputSpace,
        render::{render, ProcessingStep, RenderOptions, StepSet},
    },
    rawimage::RawImageData,
    rawsource::RawSource,
};
use std::path::Path;

#[derive(Debug, Default, Clone, Copy)]
pub struct RawlerDecoder;

impl RawDecoder for RawlerDecoder {
    fn decode(&self, path: &Path, profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
        if profile != RawOutputProfile::Srgb {
            return Err(RawError::Decode(
                "Camera-linear RAW data cannot be encoded as display sRGB8; use decode_linear".into()
            ));
        }
        self.decode_linear(path, profile)?
            .to_srgb8()
            .map_err(|error| RawError::Decode(format!("Could not convert linear RAW image to sRGB preview: {error}")))
    }

    fn decode_linear(&self, path: &Path, profile: RawOutputProfile) -> Result<LinearPixelBuffer, RawError> {
        let source = RawSource::new(path)
            .map_err(|error| RawError::Decode(format!("Could not open RAW file: {error}")))?;
        let decoder = rawler::get_decoder(&source)
            .map_err(|error| RawError::Decode(error.to_string()))?;
        let raw = decoder
            .raw_image(&source, &RawDecodeParams::default(), false)
            .map_err(|error| RawError::Decode(error.to_string()))?;

        // RawImage::linearize() deliberately stops in camera space. For the
        // normal editor working space, use Rawler's color calibration matrix
        // but omit display rendering (tone curve, profile look and transfer
        // function), preserving scene-linear sRGB values and HDR headroom.
        let (width, height, channels, samples) = match profile {
            RawOutputProfile::Srgb => {
                let options = RenderOptions {
                    steps: StepSet::all()
                        .without(ProcessingStep::ToneCurve)
                        .without(ProcessingStep::HueSatMap)
                        .without(ProcessingStep::ProfileRender)
                        .without(ProcessingStep::TransferFunction),
                    color_space: OutputSpace::Srgb,
                    extended_range: true,
                    ..RenderOptions::default()
                };
                let rendered = render(raw, &options)
                    .map_err(|error| RawError::Decode(format!("Linear sRGB RAW development failed: {error}")))?;
                (rendered.width, rendered.height, rendered.channels, rendered.data)
            }
            RawOutputProfile::Camera => {
                // Rawler's linearize pipeline applies sensor scaling, DNG
                // opcodes, demosaic and active-area crop without camera-to-RGB
                // calibration. Keep these values explicitly camera-linear.
                let developed = raw.linearize()
                    .map_err(|error| RawError::Decode(format!("Camera-linear RAW development failed: {error}")))?;
                let expected = developed.width.checked_mul(developed.height)
                    .and_then(|n| n.checked_mul(developed.cpp))
                    .ok_or_else(|| RawError::Decode("Developed RAW dimensions overflow".into()))?;
                let samples = match &developed.data {
                    RawImageData::Float(values) if values.len() == expected => values.clone(),
                    RawImageData::Float(_) => return Err(RawError::Decode(
                        "Rawler returned a developed float buffer with an unexpected length".into()
                    )),
                    RawImageData::Integer(_) => return Err(RawError::Decode(
                        "Rawler linearize returned integer samples; expected scene-linear f32 data".into()
                    )),
                };
                (developed.width, developed.height, developed.cpp, samples)
            }
        };

        if width == 0 || height == 0 || !matches!(channels, 1 | 3 | 4) {
            return Err(RawError::Decode(format!(
                "Unsupported developed RAW layout: {width}x{height}, {channels} channels"
            )));
        }
        let expected = width.checked_mul(height).and_then(|n| n.checked_mul(channels))
            .ok_or_else(|| RawError::Decode("Developed RAW dimensions overflow".into()))?;
        if samples.len() != expected {
            return Err(RawError::Decode(
                "Rawler returned a developed float buffer with an unexpected length".into()
            ));
        }

        // Preserve scene-linear headroom and negative intermediate values.
        // Grayscale is expanded; four-channel data drops the auxiliary plane.
        let output_len = width.checked_mul(height).and_then(|n| n.checked_mul(3))
            .ok_or_else(|| RawError::Decode("RGB output dimensions overflow".into()))?;
        let mut rgb = Vec::with_capacity(output_len);
        for pixel in samples.chunks_exact(channels) {
            if channels == 1 {
                rgb.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]);
            } else {
                rgb.extend_from_slice(&pixel[..3]);
            }
        }
        LinearPixelBuffer::new(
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
            // Some cameras embed a preview at the same dimensions as the active
            // sensor area. Compare pixels rather than assuming the RAW render
            // must always have larger dimensions than its embedded JPEG.
            assert_ne!(
                image.data,
                preview.to_rgb8().into_raw(),
                "NEF decoding must develop sensor data, not return the embedded preview"
            );
        }
        assert_eq!(image.channels, 3);
    }
}
