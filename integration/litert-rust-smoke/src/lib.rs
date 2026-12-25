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
/// The later AP FFI boundary can place this value behind a Mutex for worker-thread access.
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
