struct Params {
    dimensions: vec2<u32>, _padding: vec2<u32>,
    tone: vec4<f32>, tone2: vec4<f32>,
};
@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: Params;
fn smoothstep_safe(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dimensions.x || gid.y >= params.dimensions.y) { return; }
    let p = vec2<i32>(gid.xy);
    let src = textureLoad(source_image, p, 0);
    let exposed = src.rgb * params.tone.x;
    let y = max(dot(exposed, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
    let hm = smoothstep_safe(0.5, 1.5, y);
    let sm = 1.0 - smoothstep_safe(0.0, 0.5, y);
    let wm = smoothstep_safe(0.65, 1.5, y);
    let bm = 1.0 - smoothstep_safe(0.0, 0.35, y);
    let contrasted = (exposed - vec3<f32>(0.18)) * params.tone.y + vec3<f32>(0.18);
    let shift = params.tone.z * hm * 0.25 + params.tone.w * sm * 0.25
        + params.tone2.x * wm * 0.2 + params.tone2.y * bm * 0.2;
    textureStore(output_image, p, vec4<f32>(max(contrasted + vec3<f32>(shift), vec3<f32>(0.0)), src.a));
}