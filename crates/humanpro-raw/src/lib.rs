//! LibRaw integration boundary; no FFI types escape this crate.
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

#[cfg(target_env = "msvc")]
mod libraw_backend;
#[cfg(target_env = "msvc")]
pub use libraw_backend::LibRawDecoder;

#[cfg(not(target_env = "msvc"))]
#[derive(Debug, Default, Clone, Copy)]
pub struct LibRawDecoder;

#[cfg(not(target_env = "msvc"))]
impl RawDecoder for LibRawDecoder {
    fn decode(&self, _path: &Path, _profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
        Err(RawError::Decode("Bundled LibRaw backend is available only on Windows MSVC builds".into()))
    }
}
