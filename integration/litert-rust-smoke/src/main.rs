use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use ap_litert_smoke::{AbpnRuntime, BLEMISH_SIZE, SMOOTH_SIZE};

fn patterned_input(width: usize, input_len: usize) -> Vec<f32> {
    (0..input_len)
        .map(|index| {
            let channel = index % 3;
            let pixel = index / 3;
            let x = pixel % width;
            let y = pixel / width;
            ((x * 3 + y * 5 + channel * 47) % 256) as f32 / 255.0
        })
        .collect()
}

fn verify_session_reuse(label: &str, first: &[f32], second: &[f32]) -> Result<(), Box<dyn Error>> {
    if first.len() != second.len() {
        return Err(format!("{label}: repeated inference changed output length").into());
    }
    let max_error = first.iter().zip(second).fold(0.0_f32, |max_error, (a, b)| {
        max_error.max((a - b).abs())
    });
    if !max_error.is_finite() || max_error > 1.0e-6 {
        return Err(format!(
            "{label}: persistent-session repeat mismatch, max_abs_error={max_error}"
        ).into());
    }
    println!("{label}: persistent session reuse OK; max_abs_error={max_error:.8}");
    Ok(())
}

fn write_output(
    label: &str,
    output: &[f32],
    output_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let min = output.iter().copied().fold(f32::INFINITY, f32::min);
    let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut bytes = Vec::with_capacity(output.len() * 4);
    for value in output {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output_dir.join(format!("{label}.f32le")), bytes)?;
    println!(
        "{label}: OK; output_elements={}; output_range=[{min:.6},{max:.6}]",
        output.len()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let smooth = args.next().ok_or(
        "usage: ap-litert-rust-smoke <smooth.tflite> <blemish.tflite> <output-directory>",
    )?;
    let blemish = args.next().ok_or(
        "usage: ap-litert-rust-smoke <smooth.tflite> <blemish.tflite> <output-directory>",
    )?;
    let output_dir = PathBuf::from(args.next().ok_or(
        "usage: ap-litert-rust-smoke <smooth.tflite> <blemish.tflite> <output-directory>",
    )?);
    if args.next().is_some() {
        return Err("unexpected extra arguments".into());
    }
    fs::create_dir_all(&output_dir)?;

    // Both models are loaded and compiled once. The same preallocated LiteRT
    // sessions are reused for every inference made by this runtime instance.
    let mut runtime = AbpnRuntime::load(smooth, blemish)?;
    let smooth_input = patterned_input(SMOOTH_SIZE, SMOOTH_SIZE * SMOOTH_SIZE * 3);
    let smooth_output = runtime.run_smoothing(&smooth_input)?;
    let smooth_repeat = runtime.run_smoothing(&smooth_input)?;
    verify_session_reuse("smoothing", &smooth_output, &smooth_repeat)?;
    write_output("smoothing", &smooth_output, &output_dir)?;

    let blemish_input = patterned_input(BLEMISH_SIZE, BLEMISH_SIZE * BLEMISH_SIZE * 3);
    let blemish_output = runtime.run_blemish(&blemish_input)?;
    let blemish_repeat = runtime.run_blemish(&blemish_input)?;
    verify_session_reuse("blemish", &blemish_output, &blemish_repeat)?;
    write_output("blemish", &blemish_output, &output_dir)?;
    Ok(())
}
