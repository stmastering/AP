use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

use litert::{
    LiteRTModelExecutor, LiteRtHwAccelerator, Options, SignatureIndex,
};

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

fn run_model(
    label: &str,
    path: &Path,
    input_len: usize,
    output_len: usize,
    output_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let options = Options::create_with_accelerator(LiteRtHwAccelerator::Cpu)?;
    let mut runner = LiteRTModelExecutor::from_file(path, &options)?
        .signature_runner(SignatureIndex::DEFAULT)?;

    let width = if label == "smoothing" { 512 } else { 768 };
    let input = patterned_input(width, input_len);
    runner.set_input("image", &input)?.run()?;

    let mut output = vec![0.0_f32; output_len];
    runner.get_output("output", &mut output)?;

    if output.iter().any(|value| !value.is_finite()) {
        return Err(format!("{label}: inference returned NaN or infinity").into());
    }
    let min = output.iter().copied().fold(f32::INFINITY, f32::min);
    let max = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if min < -1.0e-4 || max > 1.0001 {
        return Err(format!("{label}: output outside expected [0,1] range: [{min},{max}]").into());
    }

    let mut bytes = Vec::with_capacity(output.len() * 4);
    for value in &output {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(output_dir.join(format!("{label}.f32le")), bytes)?;

    println!(
        "{label}: OK; input_elements={input_len}; output_elements={output_len}; output_range=[{min:.6},{max:.6}]"
    );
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

    run_model(
        "smoothing",
        Path::new(&smooth),
        512 * 512 * 3,
        512 * 512 * 3,
        &output_dir,
    )?;
    run_model(
        "blemish",
        Path::new(&blemish),
        768 * 768 * 3,
        768 * 768,
        &output_dir,
    )?;
    Ok(())
}
