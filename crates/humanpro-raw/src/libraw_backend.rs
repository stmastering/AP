use crate::{RawDecoder, RawError, RawOutputProfile};
use humanpro_imaging::{decode_bytes, PixelBuffer};
use rawlib::{
    extract_image_with_options, extract_thumbnail_with_info, DecodeOptions, ImageFormat,
};

use std::path::Path;

#[derive(Debug, Default, Clone, Copy)]
pub struct LibRawDecoder;

impl RawDecoder for LibRawDecoder {
    fn decode(&self, path: &Path, profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
        if profile == RawOutputProfile::Srgb
            && prefers_embedded_jpeg_thumbnail(path)
            && let Ok(thumbnail) = extract_thumbnail_with_info(path)
            && matches!(thumbnail.format, ImageFormat::Jpeg)
            && let Ok(decoded) = decode_bytes(&thumbnail.data)
        {
            return Ok(decoded.pixels);
        }

        let options = DecodeOptions {
            half_size: false,
            demosaic_quality: 3,
            output_bps: 8,
            no_auto_bright: true,
            output_color: match profile {
                RawOutputProfile::Srgb => 1,
                RawOutputProfile::Camera => 0,
            },
            linear_gamma: false,
            use_camera_wb: true,
        };
        let image = extract_image_with_options(path, &options)
            .map_err(|error| RawError::Decode(error.to_string()))?;
        if !matches!(image.format, ImageFormat::Bitmap) {
            return Err(RawError::Decode(format!(
                "LibRaw returned an unsupported image format: {:?}",
                image.format
            )));
        }
        bitmap_to_pixels(image.width, image.height, image.colors, image.bits, &image.data)
    }
}

fn bitmap_to_pixels(
    width: u16,
    height: u16,
    colors: u16,
    bits: u16,
    data: &[u8],
) -> Result<PixelBuffer, RawError> {
    if colors != 3 || bits != 8 {
        return Err(RawError::Decode(format!(
            "unsupported LibRaw bitmap layout: {colors} channels at {bits} bits"
        )));
    }
    let width = u32::from(width);
    let height = u32::from(height);
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| RawError::Decode("LibRaw image dimensions overflow".into()))?;
    if data.len() != expected {
        return Err(RawError::Decode(format!(
            "LibRaw returned {} bytes, expected {expected}",
            data.len()
        )));
    }
    PixelBuffer::new(width, height, 3, data.to_vec())
        .map_err(|error| RawError::Decode(error.to_string()))
}

fn prefers_embedded_jpeg_thumbnail(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "nef" | "nrw" | "raf"
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_thumbnail_preference_matches_python_raw_loader() {
        assert!(prefers_embedded_jpeg_thumbnail(Path::new("portrait.NEF")));
        assert!(prefers_embedded_jpeg_thumbnail(Path::new("portrait.nrw")));
        assert!(prefers_embedded_jpeg_thumbnail(Path::new("portrait.RAF")));
        assert!(!prefers_embedded_jpeg_thumbnail(Path::new("portrait.CR3")));
        assert!(!prefers_embedded_jpeg_thumbnail(Path::new("portrait.ARW")));
    }

    #[test]
    fn decodes_real_raw_fixture_when_ci_path_is_set() {
        let Ok(path) = std::env::var("HUMANPRO_RAW_TEST_IMAGE") else {
            return;
        };
        let image = LibRawDecoder
            .decode(Path::new(&path), RawOutputProfile::Srgb)
            .expect("LibRaw should decode the CI RAW fixture");
        assert!(image.width > 0 && image.height > 0);
        assert_eq!(image.channels, 3);
        assert_eq!(
            image.data.len(),
            image.width as usize * image.height as usize * 3
        );
    }

    #[test]
    fn uses_jpeg_thumbnail_for_nef_fixture_when_ci_path_is_set() {
        let Ok(path) = std::env::var("HUMANPRO_RAW_NEF_THUMBNAIL_TEST_IMAGE") else {
            return;
        };
        let path = Path::new(&path);
        let thumbnail = extract_thumbnail_with_info(path)
            .expect("LibRaw should extract the Nikon NEF preview");
        assert!(matches!(thumbnail.format, ImageFormat::Jpeg));
        let expected = decode_bytes(&thumbnail.data)
            .expect("embedded JPEG preview should decode")
            .pixels;
        let decoded = LibRawDecoder
            .decode(path, RawOutputProfile::Srgb)
            .expect("RAW loader should use the embedded JPEG preview");
        assert_eq!(decoded.width, expected.width);
        assert_eq!(decoded.height, expected.height);
        assert_eq!(decoded.data, expected.data);
        assert_eq!(decoded.channels, 3);
    }

    #[test]
    fn rejects_non_rgb8_libraw_bitmaps() {
        assert!(bitmap_to_pixels(1, 1, 1, 8, &[0]).is_err());
        assert!(bitmap_to_pixels(1, 1, 3, 16, &[0; 6]).is_err());
        assert!(bitmap_to_pixels(2, 1, 3, 8, &[0; 3]).is_err());
    }
}
