//! RAW decoding boundary. The backend uses the same pinned rawler engine as RapidRAW.
use std::path::Path;
use thiserror::Error;
use humanpro_imaging::{LinearPixelBuffer, PixelBuffer};

#[derive(Debug, Error)]
pub enum RawError {
    #[error("unsupported RAW format")] UnsupportedFormat,
    #[error("RAW decode failed: {0}")] Decode(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawOutputProfile { Srgb, Camera }

pub trait RawDecoder: Send + Sync {
    /// Decode to the legacy display-oriented sRGB8 representation.
    fn decode(&self, path: &Path, profile: RawOutputProfile) -> Result<PixelBuffer, RawError>;

    /// Decode to scene-linear working pixels. Implementations should override this
    /// to avoid quantizing RAW data to 8-bit before the develop pipeline.
    fn decode_linear(&self, path: &Path, profile: RawOutputProfile) -> Result<LinearPixelBuffer, RawError> {
        if profile == RawOutputProfile::Camera {
            return Err(RawError::Decode(
                "Legacy decoder cannot provide camera-linear data".into()
            ));
        }
        let display = self.decode(path, profile)?;
        LinearPixelBuffer::from_srgb8(&display)
            .map_err(|error| RawError::Decode(format!("Could not convert decoded image to linear working space: {error}")))
    }
}

mod rawler_backend;
pub use rawler_backend::RawlerDecoder;

#[cfg(test)]
mod tests {
    use super::*;

    struct DisplayOnlyDecoder;

    impl RawDecoder for DisplayOnlyDecoder {
        fn decode(&self, _path: &Path, _profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
            PixelBuffer::new(1, 1, 3, vec![0, 128, 255])
                .map_err(|error| RawError::Decode(error.to_string()))
        }
    }

    #[test]
    fn default_linear_decode_converts_legacy_srgb_output() {
        let decoded = DisplayOnlyDecoder
            .decode_linear(Path::new("unused"), RawOutputProfile::Srgb)
            .expect("legacy decoder output should convert to linear");
        assert_eq!((decoded.width, decoded.height, decoded.channels), (1, 1, 3));
        assert_eq!(decoded.data[0], 0.0);
        assert!((decoded.data[1] - 0.21586).abs() < 0.0001);
        assert_eq!(decoded.data[2], 1.0);
    }

    #[test]
    fn legacy_decoder_does_not_mislabel_srgb_as_camera_linear() {
        let result = DisplayOnlyDecoder.decode_linear(Path::new("unused"), RawOutputProfile::Camera);
        assert!(matches!(result, Err(RawError::Decode(message)) if message.contains("camera-linear")));
    }
}
