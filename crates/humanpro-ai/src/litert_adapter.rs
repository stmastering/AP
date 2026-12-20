//! Native LiteRT execution for the two bundled ABPN TFLite models.
use crate::{AiError, RetouchEngine, RetouchRequest};
use cv_core::MatLike;
use cv_photo::InpaintMethod;
use litert::{
    CompilationOptions, CompiledModel, ElementType, Environment, Model, TensorBuffer, TensorShape,
};
use std::{path::Path, sync::Mutex};

const SMOOTH_SHAPE: [i32; 4] = [1, 512, 512, 3];
const BLEMISH_INPUT_SHAPE: [i32; 4] = [1, 768, 768, 3];
const BLEMISH_OUTPUT_SHAPE: [i32; 4] = [1, 768, 768, 1];

struct ModelStage {
    // Buffers drop before CompiledModel/Environment; LiteRT requires the environment alive.
    inputs: Vec<TensorBuffer>,
    outputs: Vec<TensorBuffer>,
    compiled: CompiledModel,
    input_len: usize,
    output_len: usize,
}

impl ModelStage {
    fn load(path: &Path, expected_input: &[i32], expected_output: &[i32]) -> Result<Self, AiError> {
        let env = Environment::new()
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT environment: {e}")))?;
        let model = Model::from_file(path)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT model {}: {e}", path.display())))?;
        let signature = model.signature(0)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT signature: {e}")))?;
        let input_count = signature.input_count()
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT input metadata: {e}")))?;
        let output_count = signature.output_count()
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT output metadata: {e}")))?;
        if input_count != 1 || output_count != 1 {
            return Err(AiError::ModelUnavailable(format!(
                "ABPN model must have exactly one input and output; got {input_count}/{output_count}"
            )));
        }
        let input_shape = signature.input_shape(0)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT input shape: {e}")))?;
        let output_shape = signature.output_shape(0)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT output shape: {e}")))?;
        drop(signature);
        validate_shape(&input_shape, expected_input, "input")?;
        validate_shape(&output_shape, expected_output, "output")?;
        let input_len = input_shape.num_elements();
        let output_len = output_shape.num_elements();
        let input = TensorBuffer::managed_host(&env, &input_shape)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT input buffer: {e}")))?;
        let output = TensorBuffer::managed_host(&env, &output_shape)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT output buffer: {e}")))?;
        let options = CompilationOptions::new()
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT compilation options: {e}")))?;
        let compiled = CompiledModel::new(env, model, &options)
            .map_err(|e| AiError::ModelUnavailable(format!("LiteRT model compilation: {e}")))?;
        Ok(Self {
            inputs: vec![input],
            outputs: vec![output],
            compiled,
            input_len,
            output_len,
        })
    }

    fn run(&mut self, values: &[f32]) -> Result<Vec<f32>, AiError> {
        if values.len() != self.input_len {
            return Err(AiError::Inference(format!(
                "ABPN input tensor length mismatch: {} != {}", values.len(), self.input_len
            )));
        }
        {
            let mut input = self.inputs[0].lock_for_write::<f32>()
                .map_err(|e| AiError::Inference(format!("LiteRT input lock: {e}")))?;
            input.copy_from_slice(values);
        }
        self.compiled.run(&mut self.inputs, &mut self.outputs)
            .map_err(|e| AiError::Inference(format!("LiteRT inference: {e}")))?;
        let output = self.outputs[0].lock_for_read::<f32>()
            .map_err(|e| AiError::Inference(format!("LiteRT output lock: {e}")))?;
        if output.len() != self.output_len || output.iter().any(|v| !v.is_finite()) {
            return Err(AiError::Inference("ABPN returned invalid tensor data".into()));
        }
        Ok(output.to_vec())
    }
}

fn validate_shape(shape: &TensorShape, expected: &[i32], kind: &str) -> Result<(), AiError> {
    if shape.element_type != ElementType::Float32 || shape.dims != expected {
        return Err(AiError::ModelUnavailable(format!(
            "ABPN {kind} tensor contract mismatch: {:?}/{:?}; expected {:?}/Float32",
            shape.dims, shape.element_type, expected
        )));
    }
    Ok(())
}

struct AbpnModels {
    smooth: ModelStage,
    blemish: ModelStage,
}

pub struct LiteRtAbpnRetouchEngine {
    models: Mutex<AbpnModels>,
}

impl LiteRtAbpnRetouchEngine {
    pub fn load(
        smooth_model: impl AsRef<Path>,
        blemish_model: impl AsRef<Path>,
    ) -> Result<Self, AiError> {
        let smooth = ModelStage::load(smooth_model.as_ref(), &SMOOTH_SHAPE, &SMOOTH_SHAPE)?;
        let blemish = ModelStage::load(
            blemish_model.as_ref(), &BLEMISH_INPUT_SHAPE, &BLEMISH_OUTPUT_SHAPE,
        )?;
        Ok(Self { models: Mutex::new(AbpnModels { smooth, blemish }) })
    }
}

impl RetouchEngine for LiteRtAbpnRetouchEngine {
    fn retouch(&self, request: RetouchRequest<'_>) -> Result<Vec<u8>, AiError> {
        let RetouchRequest { bgr, width, height, face_mask, face_boxes, strength } = request;
        let pixels = (width as usize).checked_mul(height as usize)
            .ok_or_else(|| AiError::Inference("image dimensions overflow".into()))?;
        let expected_bytes = pixels.checked_mul(3)
            .ok_or_else(|| AiError::Inference("image byte count overflow".into()))?;
        if width == 0 || height == 0 || bgr.len() != expected_bytes {
            return Err(AiError::Inference("ABPN expects packed BGR8 input".into()));
        }
        if face_mask.len() != pixels {
            return Err(AiError::Inference("ABPN face-mask dimensions mismatch".into()));
        }
        if !strength.is_finite() {
            return Err(AiError::Inference("ABPN strength must be finite".into()));
        }
        let amount = strength.clamp(0.0, 1.0);
        if amount <= 0.0 || face_boxes.is_empty() {
            return Ok(bgr.to_vec());
        }
        let mut result = bgr.to_vec();
        let mut models = self.models.lock()
            .map_err(|_| AiError::Inference("ABPN model mutex poisoned".into()))?;

        for face in face_boxes {
            if ![face.left, face.top, face.right, face.bottom].iter().all(|v| v.is_finite()) {
                continue;
            }
            let (x0, y0, x1, y1) = face.abpn_square_crop();
            let side = usize::try_from(x1 - x0)
                .map_err(|_| AiError::Inference("invalid ABPN crop size".into()))?;
            if side == 0 || side > (width.max(height) as usize).saturating_mul(2) {
                continue;
            }
            let crop_rgb = crop_replicate_bgr_to_rgb(bgr, width as usize, height as usize, x0, y0, side);
            let input512 = resize_rgb_area(&crop_rgb, side, side, 512, 512);
            let smooth_input = normalize_rgb(&input512);
            let smooth_layer = models.smooth.run(&smooth_input)?;
            let source512: Vec<f32> = input512.iter().map(|&v| v as f32 / 255.0).collect();
            let mut smoothed512 = vec![0u8; source512.len()];
            for i in 0..source512.len() {
                let mg = ((smooth_layer[i] - 0.5) * amount + 0.5).clamp(0.0, 1.0);
                let source = source512[i];
                let value = ((1.0 - 2.0 * mg) * source * source + 2.0 * mg * source)
                    .clamp(0.0, 1.0);
                smoothed512[i] = (value * 255.0).round_ties_even() as u8;
            }
            let smoothed_rgb = resize_rgb_cubic(&smoothed512, 512, 512, side, side);
            let (rgb_pixels, rgb_remainder) = smoothed_rgb.as_chunks::<3>();
            debug_assert!(rgb_remainder.is_empty());
            let mut smoothed_bgr: Vec<u8> = rgb_pixels.iter()
                .flat_map(|p| [p[2], p[1], p[0]])
                .collect();
            let blemish_input_rgb = resize_rgb_area(&crop_rgb, side, side, 768, 768);
            let blemish_input = normalize_rgb(&blemish_input_rgb);
            let blemish_output = models.blemish.run(&blemish_input)?;
            let probability = resize_plane_linear(&blemish_output, 768, 768, side, side);
            let mut soft = vec![0.0f32; side * side];
            let mut binary = vec![0.0f32; side * side];
            for (i, value) in soft.iter_mut().enumerate() {
                *value = ((probability[i] - 0.35) / 0.15).clamp(0.0, 1.0);
                binary[i] = if probability[i] > 0.35 { 1.0 } else { 0.0 };
            }
            if binary.iter().any(|&v| v > 0.0) {
                let base_bgr = smoothed_bgr.clone();
                let repaired_bgr = telea_fill(&base_bgr, &binary, side)?;
                let soft = gaussian_blur(&soft, side, side, 1.0);
                for (i, &soft_value) in soft.iter().enumerate() {
                    let alpha = soft_value * amount;
                    for c in 0..3 {
                        let index = i * 3 + c;
                        let base = base_bgr[index] as f32;
                        let repaired = repaired_bgr[index] as f32;
                        smoothed_bgr[index] = (base * (1.0 - alpha) + repaired * alpha)
                            .clamp(0.0, 255.0) as u8;
                    }
                }
            }

            let dx0 = x0.max(0) as usize;
            let dy0 = y0.max(0) as usize;
            let dx1 = x1.min(width as i32).max(0) as usize;
            let dy1 = y1.min(height as i32).max(0) as usize;
            if dx1 <= dx0 || dy1 <= dy0 { continue; }
            let src_x0 = dx0 as i32 - x0;
            let src_y0 = dy0 as i32 - y0;
            let region_width = dx1 - dx0;
            let region_height = dy1 - dy0;
            let alpha_region = crop_mask_region(face_mask, width as usize, dx0, dy0, region_width, region_height);
            let alpha = gaussian_blur(&alpha_region, region_width, region_height, 1.2);
            for y in 0..region_height {
                for x in 0..region_width {
                    let image_index = ((dy0 + y) * width as usize + dx0 + x) * 3;
                    let crop_index = ((src_y0 as usize + y) * side + src_x0 as usize + x) * 3;
                    let a = (alpha[y * region_width + x] * amount).clamp(0.0, 1.0);
                    for c in 0..3 {
                        let generated = smoothed_bgr[crop_index + c] as f32;
                        let original = result[image_index + c] as f32;
                        result[image_index + c] = composite_channel(
                            original as u8,
                            generated as u8,
                            a,
                        );
                    }
                }
            }
        }
        Ok(result)
    }
}

fn crop_replicate_bgr_to_rgb(
    bgr: &[u8], width: usize, height: usize, x0: i32, y0: i32, side: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; side * side * 3];
    for y in 0..side {
        let sy = (y0 + y as i32).clamp(0, height as i32 - 1) as usize;
        for x in 0..side {
            let sx = (x0 + x as i32).clamp(0, width as i32 - 1) as usize;
            let src = (sy * width + sx) * 3;
            let dst = (y * side + x) * 3;
            out[dst] = bgr[src + 2];
            out[dst + 1] = bgr[src + 1];
            out[dst + 2] = bgr[src];
        }
    }
    out
}

fn composite_channel(original: u8, generated: u8, alpha: f32) -> u8 {
    (original as f32 * (1.0 - alpha) + generated as f32 * alpha)
        .round_ties_even()
        .clamp(0.0, 255.0) as u8
}

fn normalize_rgb(rgb: &[u8]) -> Vec<f32> {
    rgb.iter().map(|&v| v as f32 / 255.0).collect()
}

fn resize_rgb_area(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    if sw <= dw && sh <= dh { return resize_rgb_linear(src, sw, sh, dw, dh); }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let y0 = y as f32 * sy;
        let y1 = (y + 1) as f32 * sy;
        for x in 0..dw {
            let x0 = x as f32 * sx;
            let x1 = (x + 1) as f32 * sx;
            let mut accum = [0.0f32; 3];
            let mut total = 0.0f32;
            for iy in y0.floor() as usize..(y1.ceil() as usize).min(sh) {
                let wy = (y1.min((iy + 1) as f32) - y0.max(iy as f32)).max(0.0);
                for ix in x0.floor() as usize..(x1.ceil() as usize).min(sw) {
                    let wx = (x1.min((ix + 1) as f32) - x0.max(ix as f32)).max(0.0);
                    let weight = wx * wy;
                    let index = (iy * sw + ix) * 3;
                    for c in 0..3 { accum[c] += src[index + c] as f32 * weight; }
                    total += weight;
                }
            }
            let dst = (y * dw + x) * 3;
            for c in 0..3 { out[dst + c] = (accum[c] / total.max(1e-8)).round_ties_even().clamp(0.0,255.0) as u8; }
        }
    }
    out
}

fn resize_rgb_linear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let ybase = fy.floor() as isize;
        let wy = fy - ybase as f32;
        let y0 = ybase.clamp(0, sh as isize - 1) as usize;
        let y1 = (ybase + 1).clamp(0, sh as isize - 1) as usize;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let xbase = fx.floor() as isize;
            let wx = fx - xbase as f32;
            let x0 = xbase.clamp(0, sw as isize - 1) as usize;
            let x1 = (xbase + 1).clamp(0, sw as isize - 1) as usize;
            for c in 0..3 {
                let p00 = src[(y0 * sw + x0) * 3 + c] as f32;
                let p01 = src[(y0 * sw + x1) * 3 + c] as f32;
                let p10 = src[(y1 * sw + x0) * 3 + c] as f32;
                let p11 = src[(y1 * sw + x1) * 3 + c] as f32;
                let top = p00 + (p01 - p00) * wx;
                let bottom = p10 + (p11 - p10) * wx;
                out[(y * dw + x) * 3 + c] = (top + (bottom - top) * wy).round_ties_even().clamp(0.0,255.0) as u8;
            }
        }
    }
    out
}

fn cubic_coefficients(frac: f32) -> [i32; 4] {
    // OpenCV INTER_CUBIC uses A=-0.75 and 11-bit fixed-point coefficients
    // for 8-bit images. Quantizing the coefficients before both separable
    // passes avoids the ±1 drift from floating-point accumulation.
    let a = -0.75f32;
    let one_minus = 1.0 - frac;
    let c0 = ((a * (frac + 1.0) - 5.0 * a) * (frac + 1.0) + 8.0 * a)
        * (frac + 1.0)
        - 4.0 * a;
    let c1 = ((a + 2.0) * frac - (a + 3.0)) * frac * frac + 1.0;
    let c2 = ((a + 2.0) * one_minus - (a + 3.0)) * one_minus * one_minus + 1.0;
    let c3 = 1.0 - c0 - c1 - c2;
    [c0, c1, c2, c3].map(|value| (value * 2048.0).round_ties_even() as i32)
}

fn resize_rgb_cubic(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let fy = ((y as f64 + 0.5) * (sh as f64 / dh as f64) - 0.5) as f32;
        let by = fy.floor() as isize;
        let beta = cubic_coefficients(fy - by as f32);
        for x in 0..dw {
            let fx = ((x as f64 + 0.5) * (sw as f64 / dw as f64) - 0.5) as f32;
            let bx = fx.floor() as isize;
            let alpha = cubic_coefficients(fx - bx as f32);
            let mut horizontal = [[0i32; 3]; 4];
            for (ky, row) in horizontal.iter_mut().enumerate() {
                let iy = (by + ky as isize - 1).clamp(0, sh as isize - 1) as usize;
                for (kx, &weight) in alpha.iter().enumerate() {
                    let ix = (bx + kx as isize - 1).clamp(0, sw as isize - 1) as usize;
                    let index = (iy * sw + ix) * 3;
                    for channel in 0..3 {
                        row[channel] += i32::from(src[index + channel]) * weight;
                    }
                }
            }
            let index = (y * dw + x) * 3;
            for channel in 0..3 {
                let value = (0..4).map(|ky| horizontal[ky][channel] * beta[ky]).sum::<i32>();
                out[index + channel] = ((value + (1 << 21)) >> 22).clamp(0, 255) as u8;
            }
        }
    }
    out
}

fn resize_plane_linear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let yb = fy.floor() as isize;
        let wy = fy - yb as f32;
        let y0 = yb.clamp(0, sh as isize - 1) as usize;
        let y1 = (yb + 1).clamp(0, sh as isize - 1) as usize;
        for x in 0..dw {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let xb = fx.floor() as isize;
            let wx = fx - xb as f32;
            let x0 = xb.clamp(0, sw as isize - 1) as usize;
            let x1 = (xb + 1).clamp(0, sw as isize - 1) as usize;
            let a = src[y0 * sw + x0] * (1.0 - wx) + src[y0 * sw + x1] * wx;
            let b = src[y1 * sw + x0] * (1.0 - wx) + src[y1 * sw + x1] * wx;
            out[y * dw + x] = a * (1.0 - wy) + b * wy;
        }
    }
    out
}

fn reflect101(index: isize, length: usize) -> usize {
    if length <= 1 { return 0; }
    let mut i = index;
    let n = length as isize;
    while i < 0 || i >= n {
        if i < 0 { i = -i; } else { i = 2 * n - i - 2; }
    }
    i as usize
}

fn gaussian_blur(src: &[f32], width: usize, height: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || !sigma.is_finite() { return src.to_vec(); }
    let kernel_size = (sigma * 8.0 + 1.0).round_ties_even() as isize | 1;
    let radius = (kernel_size - 1) / 2;
    if radius <= 0 { return src.to_vec(); }
    let mut kernel: Vec<f32> = (-radius..=radius).map(|i| (-0.5*(i as f32/sigma).powi(2)).exp()).collect();
    let sum: f32 = kernel.iter().sum();
    for k in &mut kernel { *k /= sum; }
    let mut horizontal = vec![0.0f32; src.len()];
    for y in 0..height { for x in 0..width {
        let mut value=0.0;
        for (i,&w) in kernel.iter().enumerate() {
            let sx=reflect101(x as isize+i as isize-radius,width);
            value+=src[y*width+sx]*w;
        }
        horizontal[y*width+x]=value;
    }}
    let mut output=vec![0.0f32;src.len()];
    for y in 0..height { for x in 0..width {
        let mut value=0.0;
        for (i,&w) in kernel.iter().enumerate() {
            let sy=reflect101(y as isize+i as isize-radius,height);
            value+=horizontal[sy*width+x]*w;
        }
        output[y*width+x]=value;
    }}
    output
}

fn telea_fill(bgr: &[u8], mask: &[f32], side: usize) -> Result<Vec<u8>, AiError> {
    if bgr.len() != side * side * 3 || mask.len() != side * side {
        return Err(AiError::Inference("Telea input dimensions do not match buffers".into()));
    }
    let image = cv_core::Mat::from_vec(side as i32, side as i32, 3, bgr)
        .map_err(|e| AiError::Inference(format!("Telea image matrix: {e}")))?;
    let binary_mask: Vec<u8> = mask.iter().map(|&value| if value > 0.0 { 255 } else { 0 }).collect();
    let mask = cv_core::Mat::from_vec(side as i32, side as i32, 1, &binary_mask)
        .map_err(|e| AiError::Inference(format!("Telea mask matrix: {e}")))?;
    let repaired = cv_photo::inpaint(&image, &mask, 3.0, InpaintMethod::Telea)
        .map_err(|e| AiError::Inference(format!("OpenCV-compatible Telea inpainting: {e}")))?;
    Ok(repaired.as_bytes().to_vec())
}

fn crop_mask_region(
    mask: &[u8], image_width: usize, x: usize, y: usize, width: usize, height: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; width * height];
    for row in 0..height {
        let src = (y + row) * image_width + x;
        for col in 0..width { out[row * width + col] = mask[src + col] as f32 / 255.0; }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_rgb_resizing_is_stable() {
        let source = vec![90u8; 8 * 8 * 3];
        let reduced = resize_rgb_area(&source, 8, 8, 4, 4);
        let enlarged = resize_rgb_cubic(&reduced, 4, 4, 16, 16);
        assert!(enlarged.iter().all(|&v| v == 90));
    }

    #[test]
    fn telea_fill_matches_opencv_4x_golden_fixture() {
        // Generated with cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA), OpenCV 4.13.
        let mut image = Vec::with_capacity(9 * 9 * 3);
        for y in 0..9u8 {
            for x in 0..9u8 {
                image.extend_from_slice(&[
                    x * 17 + y * 3,
                    x * 5 + y * 19,
                    x * 11 + y * 7,
                ]);
            }
        }
        let mut mask = vec![0.0f32; 9 * 9];
        for y in 3..6 {
            for x in 3..6 { mask[y * 9 + x] = 1.0; }
        }
        let actual = telea_fill(&image, &mask, 9).unwrap();
        let expected = [
            48,57,43, 70,62,57, 92,70,71,
            57,80,54, 78,88,69, 94,92,79,
            62,102,63, 81,105,75, 98,112,87,
        ];
        let mut actual_hole = Vec::new();
        for y in 3..6 {
            for x in 3..6 {
                actual_hole.extend_from_slice(&actual[(y * 9 + x) * 3..(y * 9 + x) * 3 + 3]);
            }
        }
        assert_eq!(actual_hole, expected);
    }

    #[test]
    fn telea_fill_matches_opencv_for_thin_and_cross_shaped_defects() {
        let mut image = Vec::with_capacity(9 * 9 * 3);
        for y in 0..9u8 {
            for x in 0..9u8 {
                image.extend_from_slice(&[
                    x * 17 + y * 3,
                    x * 5 + y * 19,
                    x * 11 + y * 7,
                ]);
            }
        }

    type TeleaFixture<'a> = (&'a [(usize, usize)], &'a [u8]);
        let fixtures: [TeleaFixture<'_>; 6] = [
            (
                &[(2, 4), (3, 4), (4, 4), (5, 4), (6, 4)],
                &[44,86,49, 54,88,55, 67,92,64, 87,98,76, 104,103,87],
            ),
            (
                &[(4, 2), (4, 3), (4, 4), (4, 5), (4, 6)],
                &[75,56,58, 75,67,61, 77,82,67, 81,103,75, 84,123,82],
            ),
            (
                &[(3, 4), (4, 3), (4, 4), (4, 5), (5, 4)],
                &[59,85,57, 75,69,62, 80,94,72, 82,109,76, 94,96,79],
            ),
            (
                &[(2, 2), (3, 3), (4, 4), (5, 5), (6, 6)],
                &[39,47,35, 57,69,51, 77,92,69, 97,116,87, 117,140,105],
            ),
            (
                &[(2, 2), (2, 3), (2, 4), (3, 4), (4, 4)],
                &[39,43,34, 40,56,38, 49,81,51, 60,86,57, 74,91,67],
            ),
            (
                &[(0, 2), (0, 3), (0, 4), (0, 5), (0, 6)],
                &[29,48,30, 32,65,37, 35,84,43, 38,102,50, 40,119,56],
            ),
        ];

        for (pixels, expected) in fixtures {
            let mut mask = vec![0.0f32; 9 * 9];
            for &(x, y) in pixels {
                mask[y * 9 + x] = 1.0;
            }
            let actual = telea_fill(&image, &mask, 9).unwrap();
            let mut actual_defect = Vec::with_capacity(expected.len());
            for &(x, y) in pixels {
                actual_defect.extend_from_slice(&actual[(y * 9 + x) * 3..(y * 9 + x) * 3 + 3]);
            }
            assert_eq!(actual_defect, expected, "Telea mismatch for defect pixels {pixels:?}");
        }
    }

    #[test]
    fn telea_fill_corner_defect_stays_within_two_levels_of_opencv() {
        // The OpenCV-compatible Rust port has a documented <=2-level
        // difference at image borders; interior golden fixtures remain exact.
        let mut image = Vec::with_capacity(9 * 9 * 3);
        for y in 0..9u8 {
            for x in 0..9u8 {
                image.extend_from_slice(&[x * 17 + y * 3, x * 5 + y * 19, x * 11 + y * 7]);
            }
        }
        let pixels = [(0usize, 0usize), (1, 0), (0, 1), (1, 1)];
        let mut mask = vec![0.0f32; 9 * 9];
        for &(x, y) in &pixels {
            mask[y * 9 + x] = 1.0;
        }
        let expected = [34,40,31, 32,41,30, 36,41,33, 36,42,33];
        let actual = telea_fill(&image, &mask, 9).unwrap();
        let actual_defect: Vec<u8> = pixels.iter()
            .flat_map(|&(x, y)| actual[(y * 9 + x) * 3..(y * 9 + x) * 3 + 3].iter().copied())
            .collect();
        let max_difference = actual_defect.iter().zip(expected).map(|(&a, b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_difference <= 2, "border Telea differs from OpenCV by {max_difference} levels");
    }

    #[test]
    fn telea_fill_preserves_every_unmasked_bgr_pixel() {
        let mut image = Vec::with_capacity(9 * 9 * 3);
        for y in 0..9u8 {
            for x in 0..9u8 {
                image.extend_from_slice(&[x * 17 + y * 3, x * 5 + y * 19, x * 11 + y * 7]);
            }
        }
        let mut mask = vec![0.0f32; 9 * 9];
        for y in 2..7 {
            for x in 3..6 {
                mask[y * 9 + x] = 1.0;
            }
        }
        let repaired = telea_fill(&image, &mask, 9).unwrap();
        for (pixel, &mask_value) in mask.iter().enumerate() {
            if mask_value == 0.0 {
                let start = pixel * 3;
                assert_eq!(
                    &repaired[start..start + 3],
                    &image[start..start + 3],
                    "Telea changed unmasked BGR pixel {pixel}"
                );
            }
        }
    }

    #[test]
    fn telea_fill_rejects_mismatched_input_buffers() {
        assert!(telea_fill(&[0; 9 * 9 * 3 - 1], &[0.0; 9 * 9], 9).is_err());
        assert!(telea_fill(&[0; 9 * 9 * 3], &[0.0; 9 * 9 - 1], 9).is_err());
    }

    #[test]
    fn resize_rgb_cubic_matches_opencv_golden_fixture_with_one_level_tolerance() {
        let mut source = Vec::with_capacity(4 * 3 * 3);
        for y in 0..3u8 {
            for x in 0..4u8 {
                source.extend_from_slice(&[
                    x * 47 + y * 19 + 3,
                    x * 13 + y * 61 + 7,
                    x * 29 + y * 37 + 11,
                ]);
            }
        }
        let expected: [u8; 105] = [
            0,0,5, 14,5,16, 43,13,33, 72,21,51, 100,28,68, 129,37,86, 147,41,97,
            4,25,20, 22,30,31, 51,38,49, 80,46,66, 108,54,84, 137,62,102, 155,67,113,
            17,67,45, 35,72,56, 64,80,74, 92,88,92, 121,95,109, 150,103,127, 168,108,138,
            30,109,70, 48,113,81, 77,121,99, 106,129,117, 134,137,134, 163,145,152, 181,150,163,
            38,134,86, 56,138,97, 85,146,114, 113,154,132, 142,162,149, 171,170,167, 189,175,179
        ];
        let actual = resize_rgb_cubic(&source, 4, 3, 7, 5);
        let max_difference = actual.iter().zip(expected).map(|(&a, b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_difference <= 1, "INTER_CUBIC differs from OpenCV by {max_difference} levels");
    }

    #[test]
    fn resize_rgb_linear_matches_opencv_golden_fixture_with_one_level_tolerance() {
        let mut source = Vec::with_capacity(4 * 3 * 3);
        for y in 0..3u8 {
            for x in 0..4u8 {
                source.extend_from_slice(&[
                    x * 47 + y * 19 + 3,
                    x * 13 + y * 61 + 7,
                    x * 29 + y * 37 + 11,
                ]);
            }
        }
        let expected: [u8; 105] = [
            3,7,11, 20,12,21, 47,19,38, 73,26,54, 100,34,71, 127,41,88, 144,46,98,
            11,31,26, 27,36,36, 54,43,53, 81,51,69, 108,58,86, 135,66,102, 151,70,113,
            22,68,48, 39,73,58, 66,80,75, 93,88,92, 119,95,108, 146,102,125, 163,107,135,
            33,104,70, 50,109,80, 77,117,97, 104,124,114, 131,131,130, 157,139,147, 174,144,157,
            41,129,85, 58,134,95, 84,141,112, 111,148,128, 138,156,145, 165,163,162, 182,168,172,
        ];
        let actual = resize_rgb_linear(&source, 4, 3, 7, 5);
        let max_difference = actual.iter().zip(expected).map(|(&a, b)| a.abs_diff(b)).max().unwrap_or(0);
        assert!(max_difference <= 1, "INTER_LINEAR differs from OpenCV by {max_difference} levels");
    }

    #[test]
    fn resize_rgb_area_matches_opencv_golden_fixture() {
        let mut source = Vec::with_capacity(4 * 3 * 3);
        for y in 0..3u8 {
            for x in 0..4u8 {
                source.extend_from_slice(&[
                    x * 47 + y * 19 + 3,
                    x * 13 + y * 61 + 7,
                    x * 29 + y * 37 + 11,
                ]);
            }
        }
        let expected = [33, 34, 38, 127, 60, 96, 58, 115, 87, 152, 141, 145];
        assert_eq!(resize_rgb_area(&source, 4, 3, 2, 2), expected);
    }

    #[test]
    fn resize_plane_linear_matches_opencv_float_golden_fixture() {
        let source = [
            0.0, 0.2, 0.8, 1.0,
            0.1, 0.4, 0.6, 0.9,
            0.3, 0.5, 0.7, 1.0,
        ];
        let expected = [
            0.0, 0.071428575, 0.18571429, 0.5, 0.81428576, 0.9285714, 1.0,
            0.04, 0.12571429, 0.26285714, 0.5, 0.7371429, 0.8742857, 0.96,
            0.1, 0.20714286, 0.37857142, 0.5, 0.6214286, 0.7928571, 0.9,
            0.22, 0.3057143, 0.44285715, 0.56, 0.6814286, 0.8528571, 0.96,
            0.3, 0.37142858, 0.4857143, 0.6, 0.7214286, 0.89285713, 1.0,
        ];
        let actual = resize_plane_linear(&source, 4, 3, 7, 5);
        let max_difference = actual.iter().zip(expected).map(|(&a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_difference <= 1e-5, "float INTER_LINEAR differs from OpenCV by {max_difference}");
    }

    #[test]
    fn face_mask_feather_and_composite_match_opencv_golden_fixture() {
        let mask = [0u8, 0, 255, 0, 255, 255, 255, 0, 0];
        let alpha_region = crop_mask_region(&mask, 3, 0, 0, 3, 3);
        assert_eq!(alpha_region, [
            0.0, 0.0, 1.0,
            0.0, 1.0, 1.0,
            1.0, 0.0, 0.0,
        ]);
        let alpha = gaussian_blur(&alpha_region, 3, 3, 1.2);
        let original = [
            10,20,30, 40,50,60, 70,80,90,
            100,110,120, 130,140,150, 160,170,180,
            190,200,210, 220,230,240, 250,245,235,
        ];
        let generated = [
            200,190,180, 170,160,150, 140,130,120,
            110,100,90, 80,70,60, 50,40,30,
            20,30,40, 50,60,70, 80,90,100,
        ];
        let amount = 0.75;
        let mut actual = original;
        for (pixel, &alpha_value) in alpha.iter().enumerate() {
            let a = alpha_value * amount;
            let start = pixel * 3;
            for ((output, &original_value), &generated_value) in actual[start..start + 3]
                .iter_mut()
                .zip(&original[start..start + 3])
                .zip(&generated[start..start + 3])
            {
                *output = composite_channel(original_value, generated_value, a);
            }
        }
        let expected = [
            73,76,80, 89,91,94, 99,101,103,
            103,107,110, 111,114,116, 115,117,119,
            130,140,150, 156,166,176, 183,184,182,
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn gaussian_blur_matches_opencv_sigma_1_auto_kernel_and_reflect101() {
        let source = [0.0f32, 0.1, 0.4, 0.2, 0.8, 0.3, 0.9, 0.5, 1.0];
        let expected = [
            0.363_578_6_f32, 0.39820534, 0.42758003,
            0.45552224, 0.482_911_3, 0.506_173_1,
            0.544_490_6, 0.56492865, 0.583_047_7,
        ];
        let actual = gaussian_blur(&source, 3, 3, 1.0);
        let max_difference = actual.iter().zip(expected).map(|(&a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_difference <= 1e-6, "GaussianBlur differs from OpenCV by {max_difference}");
    }

    #[test]
    fn gaussian_blur_matches_opencv_sigma_1_2_auto_kernel() {
        let source = [0.0f32, 0.1, 0.4, 0.2, 0.8, 0.3, 0.9, 0.5, 1.0];
        let expected = [
            0.415_423_5_f32, 0.432_661_8, 0.449_354_8,
            0.466_411_5, 0.481_434_8, 0.496_005_6,
            0.517_073_5, 0.529_919_1, 0.542_413_5,
        ];
        let actual = gaussian_blur(&source, 3, 3, 1.2);
        let max_difference = actual.iter().zip(expected).map(|(&a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_difference <= 1e-6, "GaussianBlur differs from OpenCV by {max_difference}");
    }

    #[test]
    fn gaussian_blur_preserves_constant_plane() {
        let source = vec![0.4f32; 25];
        let blurred = gaussian_blur(&source, 5, 5, 1.2);
        assert!(blurred.iter().all(|v| (*v - 0.4).abs() < 1e-5));
    }
}
