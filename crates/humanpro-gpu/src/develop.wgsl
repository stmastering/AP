// HumanPro GPU develop pass, adapted from the RapidRAW WGPU compute architecture.
// Copyright (C) 2026 HumanPro contributors.
// This file is distributed under AGPL-3.0-only.
struct DevelopParams {
    dims: vec4<u32>,
    tone: vec4<f32>,
    tone2: vec4<f32>,
    white_balance: vec4<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> source_pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_pixels: array<u32>;
@group(0) @binding(2) var<uniform> params: DevelopParams;
@group(0) @binding(3) var<storage, read> curve_luts: array<u32>;

fn srgb_to_linear(value: f32) -> f32 {
    if (value <= 0.04045) {
        return value / 12.92;
    }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb(value: f32) -> f32 {
    let v = clamp(value, 0.0, 1.0);
    if (v <= 0.0031308) {
        return v * 12.92;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn apply_tone(rgb_encoded: vec3<f32>) -> vec3<f32> {
    let exposure = params.tone.x;
    let contrast = params.tone.y;
    var rgb = vec3<f32>(
        srgb_to_linear(rgb_encoded.r) * exposure * params.white_balance.x,
        srgb_to_linear(rgb_encoded.g) * exposure * params.white_balance.y,
        srgb_to_linear(rgb_encoded.b) * exposure * params.white_balance.z
    );
    let luminance = clamp(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let shadow_weight = pow(1.0 - luminance, 2.0);
    let highlight_weight = luminance * luminance;
    let tone = (params.tone.w * 0.22 * shadow_weight)
        + (params.tone.z * 0.22 * highlight_weight)
        + (params.tone2.x * 0.12 * highlight_weight * highlight_weight)
        + (params.tone2.y * 0.12 * shadow_weight * shadow_weight);
    rgb = clamp((rgb - vec3<f32>(0.18)) * contrast + vec3<f32>(0.18 + tone), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec3<f32>(linear_to_srgb(rgb.r), linear_to_srgb(rgb.g), linear_to_srgb(rgb.b));
}

fn apply_curves(rgb: vec3<f32>) -> vec3<f32> {
    let ri = u32(round(clamp(rgb.r, 0.0, 1.0) * 255.0));
    let gi = u32(round(clamp(rgb.g, 0.0, 1.0) * 255.0));
    let bi = u32(round(clamp(rgb.b, 0.0, 1.0) * 255.0));
    let r = curve_luts[256u + ri];
    let g = curve_luts[512u + gi];
    let b = curve_luts[768u + bi];
    return vec3<f32>(
        f32(curve_luts[r]) / 255.0,
        f32(curve_luts[g]) / 255.0,
        f32(curve_luts[b]) / 255.0
    );
}

fn apply_hue(rgb: vec3<f32>, degrees: f32) -> vec3<f32> {
    let angle = degrees * 0.017453292519943295;
    let cosine = cos(angle);
    let sine = sin(angle);
    let y = dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
    let i = dot(rgb, vec3<f32>(0.596, -0.274, -0.322));
    let q = dot(rgb, vec3<f32>(0.211, -0.523, 0.312));
    let rotated_i = i * cosine - q * sine;
    let rotated_q = i * sine + q * cosine;
    return clamp(vec3<f32>(
        y + 0.956 * rotated_i + 0.621 * rotated_q,
        y - 0.272 * rotated_i - 0.647 * rotated_q,
        y - 1.106 * rotated_i + 1.703 * rotated_q
    ), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_look(rgb: vec3<f32>) -> vec3<f32> {
    let saturation = 1.0 + params.color.x / 100.0;
    let vibrance = params.color.y / 100.0;
    let luminance = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let chroma = max(max(rgb.r, rgb.g), rgb.b) - min(min(rgb.r, rgb.g), rgb.b);
    let factor = max(saturation * (1.0 + vibrance * (1.0 - chroma)), 0.0);
    let adjusted = clamp(vec3<f32>(luminance) + (rgb - vec3<f32>(luminance)) * factor, vec3<f32>(0.0), vec3<f32>(1.0));
    return apply_curves(apply_hue(adjusted, params.color.z));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.dims.x) {
        return;
    }
    let packed = source_pixels[index];
    let rgb = vec3<f32>(
        f32(packed & 255u) / 255.0,
        f32((packed >> 8u) & 255u) / 255.0,
        f32((packed >> 16u) & 255u) / 255.0
    );
    var result = rgb;
    if (params.dims.y == 0u) {
        result = apply_tone(rgb);
    } else {
        result = apply_look(rgb);
    }
    let encoded = vec3<u32>(round(clamp(result, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0));
    output_pixels[index] = encoded.r | (encoded.g << 8u) | (encoded.b << 16u) | (255u << 24u);
}
