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
        let display = self.decode(path, profile)?;
        LinearPixelBuffer::from_srgb8(&display)
            .map_err(|error| RawError::Decode(format!("Could not convert decoded image to linear working space: {error}")))
    }
}

mod rawler_backend;
pub use rawler_backend::RawlerDecoder;
