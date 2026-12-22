//! RAW decoding boundary. The backend uses the same pinned rawler engine as RapidRAW.
use std::path::Path;
use thiserror::Error;
use humanpro_imaging::PixelBuffer;

#[derive(Debug, Error)]
pub enum RawError {
    #[error("unsupported RAW format")] UnsupportedFormat,
    #[error("RAW decode failed: {0}")] Decode(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawOutputProfile { Srgb, Camera }

pub trait RawDecoder: Send + Sync {
    fn decode(&self, path: &Path, profile: RawOutputProfile) -> Result<PixelBuffer, RawError>;
}

mod rawler_backend;
pub use rawler_backend::RawlerDecoder;
