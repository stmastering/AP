use std::error::Error;
use std::io::{Error as IoError, ErrorKind};
use std::path::Path;

use litert::{
    LiteRTModelExecutor, LiteRtHwAccelerator, Options, SignatureIndex, SignatureRunner,
};

pub const SMOOTH_SIZE: usize = 512;
pub const BLEMISH_SIZE: usize = 768;
const CHANNELS: usize = 3;

struct ModelSession {
    label: &'static str,
    runner: SignatureRunner<'static, 'static>,
    input_len: usize,
    output_len: usize,
}

impl ModelSession {
    fn load(
        label: &'static str,
        path: &Path,
        input_len: usize,
        output_len: usize,
        options: &Options,
    ) -> Result<Self, Box<dyn Error>> {
        // SignatureRunner owns an Arc-backed reference to the executor and its
        // preallocated tensor buffers, so the model is compiled only once.
        let runner = LiteRTModelExecutor::from_file(path, options)?
            .signature_runner(SignatureIndex::DEFAULT)?;
        Ok(Self {
            label,
            runner,
            input_len,
            output_len,
        })
    }

    fn run(&mut self, input: &[f32]) -> Result<Vec<f32>, Box<dyn Error>> {
        validate_tensor(self.label, "input", input, self.input_len)?;
        let mut output = vec![0.0_f32; self.output_len];
        self.runner
            .set_input("image", input)?
            .run()?
            .get_output("output", &mut output)?;
        validate_tensor(self.label, "output", &output, self.output_len)?;
        Ok(output)
    }
}

/// AP-owned ABPN model sessions with persistent LiteRT executors and buffers.
///
/// A runtime instance is intentionally mutated through the Rust mutable
/// reference API: callers serialize access to each stateful SignatureRunner.
/// The AP C ABI wraps this runtime in a Mutex for worker-thread access.
pub struct AbpnRuntime {
    smoothing: ModelSession,
    blemish: ModelSession,
}

impl AbpnRuntime {
    pub fn load(
        smoothing_model: impl AsRef<Path>,
        blemish_model: impl AsRef<Path>,
    ) -> Result<Self, Box<dyn Error>> {
        let options = Options::create_with_accelerator(LiteRtHwAccelerator::Cpu)?;
        let smoothing = ModelSession::load(
            "smoothing",
            smoothing_model.as_ref(),
            SMOOTH_SIZE * SMOOTH_SIZE * CHANNELS,
            SMOOTH_SIZE * SMOOTH_SIZE * CHANNELS,
            &options,
        )?;
        let blemish = ModelSession::load(
            "blemish",
            blemish_model.as_ref(),
            BLEMISH_SIZE * BLEMISH_SIZE * CHANNELS,
            BLEMISH_SIZE * BLEMISH_SIZE,
            &options,
        )?;
        Ok(Self { smoothing, blemish })
    }

    pub fn run_smoothing(&mut self, input: &[f32]) -> Result<Vec<f32>, Box<dyn Error>> {
        self.smoothing.run(input)
    }

    pub fn run_blemish(&mut self, input: &[f32]) -> Result<Vec<f32>, Box<dyn Error>> {
        self.blemish.run(input)
    }
}

fn validate_tensor(
    label: &str,
    kind: &str,
    values: &[f32],
    expected_len: usize,
) -> Result<(), Box<dyn Error>> {
    if values.len() != expected_len {
        return Err(IoError::new(
            ErrorKind::InvalidInput,
            format!("{label} {kind}: expected {expected_len} elements, got {}", values.len()),
        ).into());
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(IoError::new(
            ErrorKind::InvalidInput,
            format!("{label} {kind}: tensor contains NaN or infinity"),
        ).into());
    }
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if min < -1.0e-4 || max > 1.0001 {
        return Err(IoError::new(
            ErrorKind::InvalidInput,
            format!("{label} {kind}: values outside [0,1] range [{min},{max}]"),
        ).into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_tensor;

    #[test]
    fn rejects_wrong_tensor_length() {
        assert!(validate_tensor("smoothing", "input", &[0.5], 3).is_err());
    }

    #[test]
    fn rejects_non_finite_tensor_values() {
        assert!(validate_tensor("smoothing", "input", &[0.5, f32::NAN], 2).is_err());
        assert!(validate_tensor("smoothing", "input", &[0.5, f32::INFINITY], 2).is_err());
    }

    #[test]
    fn rejects_values_outside_normalized_range() {
        assert!(validate_tensor("smoothing", "input", &[-0.1, 0.5], 2).is_err());
        assert!(validate_tensor("smoothing", "input", &[0.5, 1.1], 2).is_err());
    }

    #[test]
    fn accepts_normalized_tensor() {
        assert!(validate_tensor("smoothing", "input", &[0.0, 0.5, 1.0], 3).is_ok());
    }
}


use std::ffi::{CStr, c_char};
use std::os::raw::c_int;
use std::sync::Mutex;

/// Opaque, thread-safe handle for the C ABI. The mutex serializes LiteRT's
/// mutable signature runners when called from Python worker threads.
pub struct ApAbpnHandle {
    runtime: Mutex<AbpnRuntime>,
}

/// Owned inference output. Release exactly once with ap_abpn_buffer_free.
#[repr(C)]
pub struct ApAbpnBuffer {
    pub data: *mut f32,
    pub len: usize,
}

impl ApAbpnBuffer {
    fn empty() -> Self {
        Self { data: std::ptr::null_mut(), len: 0 }
    }
}

unsafe fn write_error(buffer: *mut c_char, capacity: usize, message: &str) {
    if buffer.is_null() || capacity == 0 {
        return;
    }
    let bytes = message.as_bytes();
    let count = bytes.len().min(capacity - 1);
    // SAFETY: caller provides a writable buffer of at least capacity bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.cast::<u8>(), count);
        *buffer.add(count) = 0;
    }
}

/// Create both persistent CPU model sessions.
///
/// # Safety
/// All pointers must be valid for their documented lengths. out_handle must
/// point to writable storage. Paths must be NUL-terminated UTF-8 strings.
#[no_mangle]
pub unsafe extern "C" fn ap_abpn_create(
    smoothing_path: *const c_char,
    blemish_path: *const c_char,
    out_handle: *mut *mut ApAbpnHandle,
    error_buffer: *mut c_char,
    error_capacity: usize,
) -> c_int {
    if out_handle.is_null() {
        unsafe { write_error(error_buffer, error_capacity, "null out_handle") };
        return 1;
    }
    // Ensure callers never observe an uninitialized handle after any failure.
    unsafe { *out_handle = std::ptr::null_mut() };
    if smoothing_path.is_null() || blemish_path.is_null() {
        unsafe { write_error(error_buffer, error_capacity, "null model path") };
        return 1;
    }
    // SAFETY: caller guarantees valid NUL-terminated strings.
    let paths = unsafe {
        (CStr::from_ptr(smoothing_path).to_str(),
         CStr::from_ptr(blemish_path).to_str())
    };
    let (smooth, blemish) = match paths {
        (Ok(smooth), Ok(blemish)) => (smooth, blemish),
        _ => {
            unsafe { write_error(error_buffer, error_capacity, "model paths must be UTF-8") };
            return 2;
        }
    };
    match AbpnRuntime::load(smooth, blemish) {
        Ok(runtime) => {
            let handle = Box::new(ApAbpnHandle { runtime: Mutex::new(runtime) });
            unsafe { *out_handle = Box::into_raw(handle) };
            0
        }
        Err(error) => {
            unsafe { write_error(error_buffer, error_capacity, &error.to_string()) };
            3
        }
    }
}

/// Run one model: model_id 0 = smoothing, 1 = blemish.
///
/// # Safety
/// handle must be live; input must contain input_len readable floats; output
/// pointers must be writable. Release successful output exactly once using
/// ap_abpn_buffer_free.
#[no_mangle]
pub unsafe extern "C" fn ap_abpn_infer(
    handle: *mut ApAbpnHandle,
    model_id: u32,
    input: *const f32,
    input_len: usize,
    output: *mut ApAbpnBuffer,
    error_buffer: *mut c_char,
    error_capacity: usize,
) -> c_int {
    if handle.is_null() || input.is_null() || output.is_null() {
        unsafe { write_error(error_buffer, error_capacity, "null argument") };
        return 1;
    }
    unsafe { *output = ApAbpnBuffer::empty() };
    // SAFETY: caller guarantees input points to input_len readable floats.
    let input = unsafe { std::slice::from_raw_parts(input, input_len) };
    // SAFETY: handle must remain live for the duration of this call.
    let handle = unsafe { &*handle };
    let mut runtime = match handle.runtime.lock() {
        Ok(guard) => guard,
        Err(_) => {
            unsafe { write_error(error_buffer, error_capacity, "runtime mutex poisoned") };
            return 2;
        }
    };
    let result = match model_id {
        0 => runtime.run_smoothing(input),
        1 => runtime.run_blemish(input),
        _ => {
            unsafe { write_error(error_buffer, error_capacity, "unknown model id") };
            return 3;
        }
    };
    match result {
        Ok(values) => {
            let boxed = values.into_boxed_slice();
            let len = boxed.len();
            let data = Box::into_raw(boxed).cast::<f32>();
            unsafe { *output = ApAbpnBuffer { data, len } };
            0
        }
        Err(error) => {
            unsafe { write_error(error_buffer, error_capacity, &error.to_string()) };
            4
        }
    }
}

/// Release an output buffer returned by ap_abpn_infer.
///
/// # Safety
/// buffer must be an unfreed buffer returned by this library, not modified
/// by the caller. Passing it more than once is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn ap_abpn_buffer_free(buffer: ApAbpnBuffer) {
    if buffer.data.is_null() {
        return;
    }
    // SAFETY: pointer and length originate from Box<[f32]> in ap_abpn_infer.
    let slice = std::ptr::slice_from_raw_parts_mut(buffer.data, buffer.len);
    unsafe { drop(Box::from_raw(slice)) };
}

/// Destroy a handle created by ap_abpn_create.
///
/// # Safety
/// handle must be live and must not be used concurrently or after this call.
#[no_mangle]
pub unsafe extern "C" fn ap_abpn_destroy(handle: *mut ApAbpnHandle) {
    if !handle.is_null() {
        // SAFETY: ownership was transferred by Box::into_raw in ap_abpn_create.
        unsafe { drop(Box::from_raw(handle)) };
    }
}


// LiteRT 2.5.0's prebuilt Windows runtime omits accelerator-enumeration
// exports used by the Rust wrapper's optional Environment::get_available_accelerators
// method. AP explicitly requests CPU execution and does not use that discovery
// method. Keep the missing ABI symbols linkable while reporting the capability
// as unsupported (never fabricate an accelerator list).
#[cfg(target_os = "windows")]
mod windows_litert_accelerator_compat {
    use std::ffi::c_void;

    const LITERT_STATUS_UNSUPPORTED: u32 = 5;
    const LITERT_STATUS_INVALID_ARGUMENT: u32 = 1;

    #[no_mangle]
    pub unsafe extern "C" fn LiteRtGetNumAccelerators(
        _environment: *mut c_void,
        _num_accelerators: *mut usize,
    ) -> u32 {
        LITERT_STATUS_UNSUPPORTED
    }

    #[no_mangle]
    pub unsafe extern "C" fn LiteRtGetAccelerator(
        _environment: *mut c_void,
        _index: usize,
        _accelerator: *mut *mut c_void,
    ) -> u32 {
        LITERT_STATUS_UNSUPPORTED
    }

    #[no_mangle]
    pub unsafe extern "C" fn LiteRtGetAcceleratorHardwareSupport(
        _accelerator: *const c_void,
        _supported_hardware: *mut i32,
    ) -> u32 {
        LITERT_STATUS_UNSUPPORTED
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn missing_windows_accelerator_discovery_is_explicitly_unsupported() {
            assert_eq!(
                unsafe { LiteRtGetNumAccelerators(std::ptr::null_mut(), std::ptr::null_mut()) },
                LITERT_STATUS_UNSUPPORTED
            );
            assert_eq!(
                unsafe {
                    LiteRtGetAcceleratorHardwareSupport(
                        std::ptr::null(),
                        std::ptr::null_mut()
                    )
                },
                LITERT_STATUS_UNSUPPORTED
            );
            assert_eq!(LITERT_STATUS_INVALID_ARGUMENT, 1);
        }
    }
}
