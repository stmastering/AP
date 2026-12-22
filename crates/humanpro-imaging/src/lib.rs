//! Pixel buffers and image I/O.
mod io;
mod lut;
mod stage_cache;
pub use io::{decode_bytes, decode_path, encode_path, DecodedImage, ImageIoError, ImageMetadata};
pub use lut::{Lut3D, LutError};
pub use stage_cache::{RenderStage, StageCache, StageCacheKey, StageCacheStats};

use thiserror::Error;
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ImagingError {
    #[error("image dimensions must be non-zero")] EmptyDimensions,
    #[error("pixel buffer length does not match dimensions and channels")] InvalidBufferLength,
    #[error("unsupported pixel layout")] UnsupportedPixelLayout,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelBuffer { pub width: u32, pub height: u32, pub channels: u8, pub data: Vec<u8> }
impl PixelBuffer {
    pub fn new(width: u32, height: u32, channels: u8, data: Vec<u8>) -> Result<Self, ImagingError> {
        if width == 0 || height == 0 { return Err(ImagingError::EmptyDimensions); }
        if !(1..=4).contains(&channels) { return Err(ImagingError::UnsupportedPixelLayout); }
        let expected = (width as usize).checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels as usize))
            .ok_or(ImagingError::InvalidBufferLength)?;
        if data.len() != expected { return Err(ImagingError::InvalidBufferLength); }
        Ok(Self { width, height, channels, data })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn validates_shape() {
        assert!(PixelBuffer::new(2, 2, 3, vec![0; 12]).is_ok());
        assert_eq!(PixelBuffer::new(2, 2, 3, vec![0; 11]), Err(ImagingError::InvalidBufferLength));
    }
}
