// Scene-linear float compute pass. Values outside [0, 1] are intentional HDR headroom.
struct LinearDevelopParams {
    dims: vec4<u32>,
    exposure: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> source_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: LinearDevelopParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.dims.x) {
        return;
    }
    let source = source_pixels[index];
    output_pixels[index] = vec4<f32>(source.rgb * params.exposure.x, source.a);
}
