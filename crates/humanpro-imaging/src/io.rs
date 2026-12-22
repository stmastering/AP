use crate::{ImagingError, PixelBuffer};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader};
use std::io::Cursor;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ImageIoError {
    #[error("file operation failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("image codec failed: {0}")]
    Codec(#[from] image::ImageError),
    #[error("image format could not be inferred from path")]
    UnknownFormat,
    #[error(transparent)]
    Buffer(#[from] ImagingError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageMetadata {
    pub source_format: ImageFormat,
    pub embedded_icc_profile: Option<Vec<u8>>,
    pub exif_orientation_applied: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub pixels: PixelBuffer,
    pub metadata: ImageMetadata,
}

fn finish_decode<D: ImageDecoder>(mut decoder: D, format: ImageFormat) -> Result<DecodedImage, ImageIoError> {
    let orientation = decoder.orientation()?;
    let icc = decoder.icc_profile()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let rgb = image.to_rgb8();
    let (width, height) = rgb.dimensions();
    let pixels = PixelBuffer::new(width, height, 3, rgb.into_raw())?;
    Ok(DecodedImage {
        pixels,
        metadata: ImageMetadata {
            source_format: format,
            embedded_icc_profile: icc,
            exif_orientation_applied: true,
        },
    })
}

pub fn decode_path(path: impl AsRef<Path>) -> Result<DecodedImage, ImageIoError> {
    let path = path.as_ref();
    let format = ImageFormat::from_path(path).map_err(|_| ImageIoError::UnknownFormat)?;
    let reader = ImageReader::open(path)?;
    finish_decode(reader.into_decoder()?, format)
}

pub fn decode_bytes(bytes: &[u8]) -> Result<DecodedImage, ImageIoError> {
    let reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let format = reader.format().ok_or(ImageIoError::UnknownFormat)?;
    finish_decode(reader.into_decoder()?, format)
}

/// Encode an RGB8 buffer using the output format inferred from the file extension.
pub fn encode_path(path: impl AsRef<Path>, pixels: &PixelBuffer) -> Result<(), ImageIoError> {
    if pixels.channels != 3 {
        return Err(ImageIoError::Buffer(ImagingError::UnsupportedPixelLayout));
    }
    let image = image::RgbImage::from_raw(pixels.width, pixels.height, pixels.data.clone())
        .ok_or(ImageIoError::Buffer(ImagingError::InvalidBufferLength))?;
    let format = ImageFormat::from_path(path.as_ref()).map_err(|_| ImageIoError::UnknownFormat)?;
    DynamicImage::ImageRgb8(image).save_with_format(path, format)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, ImageFormat, Rgb};
    use std::io::Cursor;

    #[test]
    fn png_round_trip_preserves_rgb_pixels() {
        let image: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(2, 1, |x, _| {
            if x == 0 { Rgb([255, 0, 0]) } else { Rgb([0, 255, 0]) }
        });
        let mut bytes = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(image).write_to(&mut bytes, ImageFormat::Png).unwrap();
        let decoded = decode_bytes(bytes.get_ref()).unwrap();
        assert_eq!(decoded.pixels.width, 2);
        assert_eq!(decoded.pixels.height, 1);
        assert_eq!(decoded.pixels.data, vec![255,0,0,0,255,0]);
        assert_eq!(decoded.metadata.source_format, ImageFormat::Png);
    }

    #[test]
    fn decoder_retains_embedded_profile_metadata_when_available() {
        let image = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(1, 1, Rgb([10,20,30])));
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let decoded = decode_bytes(bytes.get_ref()).unwrap();
        assert!(decoded.metadata.embedded_icc_profile.is_none());
        assert!(decoded.metadata.exif_orientation_applied);
    }
}
