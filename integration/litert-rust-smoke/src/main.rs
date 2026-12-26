use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use ap_litert_smoke::{AbpnRuntime, BLEMISH_SIZE, SMOOTH_SIZE};

const FIXTURES: [&str; 5] = ["patterned", "midgray", "horizontal", "vertical", "checkerboard"];

fn fixture_input(width: usize, height: usize, kind: &str) -> Vec<f32> {
    let mut values = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                let value = match kind {
                    "patterned" => ((x * 3 + y * 5 + channel * 47) % 256) as f32 / 255.0,
                    "midgray" => 0.5,
                    "horizontal" => ((x * 255 / (width - 1) + channel * 23) % 256) as f32 / 255.0,
                    "vertical" => ((y * 255 / (height - 1) + channel * 23) % 256) as f32 / 255.0,
                    "checkerboard" => {
                        let base = if ((x / 8 + y / 8) % 2) == 0 { 0.08 } else { 0.92 };
                        (base + channel as f32 * 0.025).min(1.0)
                    }
                    _ => unreachable!("fixture list is static"),
                };
                values.push(value);
            }
        }
    }
    values
}

fn verify_session_reuse(label: &str, first: &[f32], second: &[f32]) -> Result<(), Box<dyn Error>> {
    if first.len() != second.len() {
        return Err(format!("{label}: repeated inference changed output length").into());
    }
    let max_error = first.iter().zip(second).fold(0.0_f32, |max_error, (a, b)| {
        max_error.max((a - b).abs())
    });
    if !max_error.is_finite() || max_error > 1.0e-6 {
        return Err(format!("{label}: persistent-session repeat mismatch, max_abs_error={max_error}").into());
    }
    println!("{label}: persistent session reuse OK; max_abs_error={max_error:.8}");
    Ok(())
}

fn write_output(label: &str, output: &[f32], output_dir: &Path) -> Result<(), Box<dyn Error>> {
    let min = output.iter().copied().fold(f32::INFINITY, f32::min);
    let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut bytes = Vec::with_capacity(output.len() * 4);
    for value in output {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output_dir.join(format!("{label}.f32le")), bytes)?;
    println!("{label}: OK; output_elements={}; output_range=[{min:.6},{max:.6}]", output.len());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let smooth = args.next().ok_or("usage: ap-litert-rust-smoke <smooth.tflite> <blemish.tflite> <output-directory>")?;
    let blemish = args.next().ok_or("usage: ap-litert-rust-smoke <smooth.tflite> <blemish.tflite> <output-directory>")?;
    let output_dir = PathBuf::from(args.next().ok_or("usage: ap-litert-rust-smoke <smooth.tflite> <blemish.tflite> <output-directory>")?);
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    fs::create_dir_all(&output_dir)?;

    // Load/compile once, then compare five deterministic input classes per model.
    let mut runtime = AbpnRuntime::load(smooth, blemish)?;
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let input = fixture_input(SMOOTH_SIZE, SMOOTH_SIZE, fixture);
        let output = runtime.run_smoothing(&input)?;
        if index == 0 {
            let repeat = runtime.run_smoothing(&input)?;
            verify_session_reuse("smoothing", &output, &repeat)?;
        }
        write_output(&format!("smoothing_{fixture}"), &output, &output_dir)?;
    }
    for (index, fixture) in FIXTURES.iter().enumerate() {
        let input = fixture_input(BLEMISH_SIZE, BLEMISH_SIZE, fixture);
        let output = runtime.run_blemish(&input)?;
        if index == 0 {
            let repeat = runtime.run_blemish(&input)?;
            verify_session_reuse("blemish", &output, &repeat)?;
        }
        write_output(&format!("blemish_{fixture}"), &output, &output_dir)?;
    }
    Ok(())
}
