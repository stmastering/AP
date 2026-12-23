//! Pixel buffers and image I/O.
mod color;
mod color_space;
mod white_balance;
mod io;
mod lut;
mod stage_cache;
pub use white_balance::{
    WhiteBalance, adaptation_log_gains, camera_to_working, from_adjustments,
    from_dual_illuminant_camera_neutral, pick_white_balance, rgb_to_lms,
    MAX_TEMPERATURE, MAX_TINT, MIN_TEMPERATURE, MIRED_PER_RELATIVE_UNIT,
    TINT_PER_RELATIVE_UNIT,
};
pub use color::{adapt_xyz_bradford, linear_rec2020_rgb_to_oklab, linear_rec2020_to_srgb, linear_srgb_to_rec2020, oklab_to_linear_rec2020_rgb, ColorTransformError};
pub use io::{decode_bytes, decode_path, encode_path, DecodedImage, ImageIoError, ImageMetadata};
pub use lut::{Lut3D, LutError};
pub use stage_cache::{RenderStage, StageCache, StageCacheKey, StageCacheStats, StageCacheValue};

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ImagingError {
    #[error("image dimensions must be non-zero")]
    EmptyDimensions,
    #[error("pixel buffer length does not match dimensions and channels")]
    InvalidBufferLength,
    #[error("unsupported pixel layout")]
    UnsupportedPixelLayout,
    #[error("linear pixel data contains a non-finite value")]
    NonFinitePixelValue,
}

/// Display/export-oriented packed pixel storage (typically sRGB, 8 bits per channel).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PixelBuffer {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub data: Vec<u8>,
}

impl PixelBuffer {
    pub fn new(width: u32, height: u32, channels: u8, data: Vec<u8>) -> Result<Self, ImagingError> {
        if width == 0 || height == 0 {
            return Err(ImagingError::EmptyDimensions);
        }
        if !(1..=4).contains(&channels) {
            return Err(ImagingError::UnsupportedPixelLayout);
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels as usize))
            .ok_or(ImagingError::InvalidBufferLength)?;
        if data.len() != expected {
            return Err(ImagingError::InvalidBufferLength);
        }
        Ok(Self { width, height, channels, data })
    }
}

/// Working-space pixels stored as linear-light f32 samples.
///
/// Unlike PixelBuffer, this type deliberately does not clamp samples to 0..1:
/// RAW development and wide-gamut transforms can produce values above 1.0 or
/// below 0.0 before the final display transform.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearPixelBuffer {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub data: Vec<f32>,
}

impl LinearPixelBuffer {
    pub fn new(
        width: u32,
        height: u32,
        channels: u8,
        data: Vec<f32>,
    ) -> Result<Self, ImagingError> {
        if width == 0 || height == 0 {
            return Err(ImagingError::EmptyDimensions);
        }
        if !(3..=4).contains(&channels) {
            return Err(ImagingError::UnsupportedPixelLayout);
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels as usize))
            .ok_or(ImagingError::InvalidBufferLength)?;
        if data.len() != expected {
            return Err(ImagingError::InvalidBufferLength);
        }
        if data.iter().any(|sample| !sample.is_finite()) {
            return Err(ImagingError::NonFinitePixelValue);
        }
        Ok(Self { width, height, channels, data })
    }

    /// Convert packed sRGB samples into linear-light working values.
    pub fn from_srgb8(source: &PixelBuffer) -> Result<Self, ImagingError> {
        if !(3..=4).contains(&source.channels) {
            return Err(ImagingError::UnsupportedPixelLayout);
        }
        let mut data = Vec::with_capacity(source.data.len());
        for pixel in source.data.chunks_exact(source.channels as usize) {
            for &sample in &pixel[..3] {
                data.push(srgb_to_linear(sample as f32 / 255.0));
            }
            if source.channels == 4 {
                data.push(pixel[3] as f32 / 255.0);
            }
        }
        Self::new(source.width, source.height, source.channels, data)
    }

    /// Convert linear working values to display-oriented sRGB8.
    ///
    /// This is a presentation conversion, not a high-dynamic-range export path:
    /// values are clipped to the display range here, at the explicit boundary.
    pub fn to_srgb8(&self) -> Result<PixelBuffer, ImagingError> {
        let mut data = Vec::with_capacity(self.data.len());
        for pixel in self.data.chunks_exact(self.channels as usize) {
            for &sample in &pixel[..3] {
                data.push((linear_to_srgb(sample) * 255.0).round() as u8);
            }
            if self.channels == 4 {
                data.push((pixel[3].clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        PixelBuffer::new(self.width, self.height, self.channels, data)
    }
}

#[inline]
fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_shape() {
        assert!(PixelBuffer::new(2, 2, 3, vec![0; 12]).is_ok());
        assert_eq!(
            PixelBuffer::new(2, 2, 3, vec![0; 11]),
            Err(ImagingError::InvalidBufferLength)
        );
    }

    #[test]
    fn linear_round_trip_preserves_srgb8_values() {
        let source = PixelBuffer::new(2, 1, 3, vec![0, 12, 64, 128, 200, 255]).unwrap();
        let linear = LinearPixelBuffer::from_srgb8(&source).unwrap();
        let round_trip = linear.to_srgb8().unwrap();
        assert_eq!(round_trip, source);
    }

    #[test]
    fn linear_buffer_preserves_hdr_headroom_until_display_conversion() {
        let linear = LinearPixelBuffer::new(1, 1, 3, vec![1.5, 0.25, -0.1]).unwrap();
        assert_eq!(linear.data, vec![1.5, 0.25, -0.1]);
        assert_eq!(linear.to_srgb8().unwrap().data[0], 255);
        assert_eq!(linear.to_srgb8().unwrap().data[2], 0);
    }

    #[test]
    fn rejects_non_finite_linear_samples() {
        assert_eq!(
            LinearPixelBuffer::new(1, 1, 3, vec![0.0, f32::NAN, 1.0]),
            Err(ImagingError::NonFinitePixelValue)
        );
    }
}
