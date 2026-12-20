use crate::{RawDecoder, RawError, RawOutputProfile};
use humanpro_imaging::{decode_bytes, PixelBuffer};
use rawlib::ffi;
use std::ffi::{CStr, c_int};
use std::path::Path;
use std::ptr::NonNull;
use std::slice;

const LIBRAW_COLORSPACE_SRGB: c_int = 1;
const LIBRAW_COLORSPACE_CAMERA_GAMMA: c_int = 10;

unsafe extern "C" {
    fn libraw_set_output_color(data: *mut ffi::libraw_data_t, value: c_int);
    fn libraw_set_output_bps(data: *mut ffi::libraw_data_t, value: c_int);
    fn libraw_set_no_auto_bright(data: *mut ffi::libraw_data_t, value: c_int);
    fn libraw_get_cam_mul(data: *mut ffi::libraw_data_t, index: c_int) -> f32;
    fn libraw_set_user_mul(data: *mut ffi::libraw_data_t, index: c_int, value: f32);
}

#[derive(Debug, Default, Clone, Copy)]
pub struct LibRawDecoder;

struct LibRawContext(NonNull<ffi::libraw_data_t>);

impl LibRawContext {
    fn new() -> Result<Self, RawError> {
        let ptr = unsafe { ffi::libraw_init(ffi::LIBRAW_OPTIONS_NONE) };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| RawError::Decode("LibRaw initialization returned null".into()))
    }

    fn ptr(&self) -> *mut ffi::libraw_data_t {
        self.0.as_ptr()
    }

    fn open(&mut self, path: &Path) -> Result<(), RawError> {
        use std::os::windows::ffi::OsStrExt;
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        let code = unsafe { ffi::libraw_open_wfile(self.ptr(), wide.as_ptr()) };
        check_code(code)
    }

    fn try_jpeg_thumbnail(&mut self) -> Option<PixelBuffer> {
        let code = unsafe { ffi::libraw_unpack_thumb(self.ptr()) };
        if code != ffi::LIBRAW_SUCCESS {
            return None;
        }
        let mut error_code = 0;
        let image = unsafe { ffi::libraw_dcraw_make_mem_thumb(self.ptr(), &mut error_code) };
        let image = NonNull::new(image)?;
        let copied = unsafe { copy_processed_image(image.as_ptr()) };
        unsafe { ffi::libraw_dcraw_clear_mem(image.as_ptr()) };
        let copied = copied.ok()?;
        if copied.image_type != ffi::LIBRAW_IMAGE_JPEG {
            return None;
        }
        decode_bytes(&copied.data).ok().map(|decoded| decoded.pixels)
    }

    fn unpack(&mut self) -> Result<(), RawError> {
        check_code(unsafe { ffi::libraw_unpack(self.ptr()) })
    }

    fn configure(&mut self, profile: RawOutputProfile) {
        let output_color = match profile {
            RawOutputProfile::Srgb => LIBRAW_COLORSPACE_SRGB,
            RawOutputProfile::Camera => LIBRAW_COLORSPACE_CAMERA_GAMMA,
        };
        unsafe {
            libraw_set_output_color(self.ptr(), output_color);
            libraw_set_output_bps(self.ptr(), 8);
            libraw_set_no_auto_bright(self.ptr(), 1);

            // rawpy's use_camera_wb=True selects LibRaw's camera multipliers.
            // The C API exposes those multipliers and the user-multiplier setter,
            // so apply the same values without exposing LibRaw's internal struct.
            let camera_mul: [f32; 4] =
                std::array::from_fn(|index| libraw_get_cam_mul(self.ptr(), index as c_int));
            if camera_mul[..3].iter().all(|value| value.is_finite() && *value > 0.0) {
                for (index, value) in camera_mul.iter().enumerate() {
                    let multiplier = if value.is_finite() && *value > 0.0 {
                        *value
                    } else {
                        1.0
                    };
                    libraw_set_user_mul(self.ptr(), index as c_int, multiplier);
                }
            } else {
                for index in 0..4 {
                    libraw_set_user_mul(self.ptr(), index, 1.0);
                }
            }
        }
    }

    fn process(&mut self) -> Result<(), RawError> {
        check_code(unsafe { ffi::libraw_dcraw_process(self.ptr()) })
    }

    fn decode_bitmap(&mut self) -> Result<PixelBuffer, RawError> {
        let mut error_code = 0;
        let image = unsafe { ffi::libraw_dcraw_make_mem_image(self.ptr(), &mut error_code) };
        let image = NonNull::new(image)
            .ok_or_else(|| RawError::Decode(libraw_error(error_code)))?;
        let copied = unsafe { copy_processed_image(image.as_ptr()) };
        unsafe { ffi::libraw_dcraw_clear_mem(image.as_ptr()) };
        let copied = copied?;
        if copied.image_type != ffi::LIBRAW_IMAGE_BITMAP {
            return Err(RawError::Decode("LibRaw returned a non-bitmap image".into()));
        }
        bitmap_to_pixels(copied.width, copied.height, copied.colors, copied.bits, &copied.data)
    }
}

impl Drop for LibRawContext {
    fn drop(&mut self) {
        unsafe { ffi::libraw_close(self.ptr()) };
    }
}

impl RawDecoder for LibRawDecoder {
    fn decode(&self, path: &Path, profile: RawOutputProfile) -> Result<PixelBuffer, RawError> {
        let mut context = LibRawContext::new()?;
        context.open(path)?;
        if profile == RawOutputProfile::Srgb && prefers_embedded_jpeg_thumbnail(path) {
            if let Some(thumbnail) = context.try_jpeg_thumbnail() {
                return Ok(thumbnail);
            }
        }
        context.unpack()?;
        context.configure(profile);
        context.process()?;
        context.decode_bitmap()
    }
}

struct ProcessedImage {
    image_type: c_int,
    width: u16,
    height: u16,
    colors: u16,
    bits: u16,
    data: Vec<u8>,
}

unsafe fn copy_processed_image(
    image: *mut ffi::libraw_processed_image_t,
) -> Result<ProcessedImage, RawError> {
    let image = unsafe { &*image };
    let data_size = image.data_size as usize;
    let data = unsafe { slice::from_raw_parts(image.data.as_ptr(), data_size) }.to_vec();
    Ok(ProcessedImage {
        image_type: image.image_type,
        width: image.width,
        height: image.height,
        colors: image.colors,
        bits: image.bits,
        data,
    })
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

fn check_code(code: c_int) -> Result<(), RawError> {
    if code == ffi::LIBRAW_SUCCESS {
        Ok(())
    } else {
        Err(RawError::Decode(libraw_error(code)))
    }
}

fn libraw_error(code: c_int) -> String {
    let message = unsafe { ffi::libraw_strerror(code) };
    if message.is_null() {
        format!("LibRaw error {code}")
    } else {
        unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
    }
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
    fn rejects_non_rgb8_libraw_bitmaps() {
        assert!(bitmap_to_pixels(1, 1, 1, 8, &[0]).is_err());
        assert!(bitmap_to_pixels(1, 1, 3, 16, &[0; 6]).is_err());
        assert!(bitmap_to_pixels(2, 1, 3, 8, &[0; 3]).is_err());
    }
}
