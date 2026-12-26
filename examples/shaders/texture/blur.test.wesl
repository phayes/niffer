// Setup writes to volume_out. The tests use @texture_view to read those same
// values through volume without copying the 3D texture.
import examples::texture::blur::neighbor_average;

@group(1) @binding(0) var volume_out: texture_storage_3d<rgba16float, write>;
@group(1) @binding(1) var volume: texture_3d<f32>;
@group(1) @binding(2) var smooth_sampler: sampler;
@group(1) @binding(3) var totals: texture_storage_3d<r32float, read_write>;

// Each workgroup sets one texel (a single cell in the volume).
// Set the center to 6 and all other texels to 0.
fn light_middle(@builtin(workgroup_id) id: vec3u) {
    textureStore(volume_out, id, vec4f(select(0.0, 6.0, all(id == vec3u(1)))));
}

// Beside the center, the average is 6 / 6 = 1. At the center and the corner,
// all six neighbors are zero.
@texture(volume_out, rgba16float, 3, 3, 3)
@texture_view(volume, volume_out)
@setup(light_middle, 3, 3, 3)
@expects(vec3f(1.0, 0.0, 0.0))
fn test_neighbor_average() -> vec3f {
    return vec3f(
        neighbor_average(volume, vec3i(0, 1, 1)).x,
        neighbor_average(volume, vec3i(1, 1, 1)).x,
        neighbor_average(volume, vec3i(0, 0, 0)).x,
    );
}

// Halfway between 0 and 6, linear filtering should give 3. Allow a small
// difference because GPUs can round the blend weights differently.
@texture(volume_out, rgba16float, 3, 3, 3)
@texture_view(volume, volume_out)
@sampler(smooth_sampler, linear, clamp_to_edge)
@setup(light_middle, 3, 3, 3)
@expects(true)
fn test_linear_sampler() -> bool {
    let between = vec3f(1.0, 1.5, 1.5) / 3.0;
    return abs(textureSampleLevel(volume, smooth_sampler, between, 0.0).x - 3.0) < 0.05;
}

// Each setup step adds the x coordinate to the current value. At x = 3,
// the texel starts at 0, becomes 3 after one step and reaches 6 after two.
fn add_x(@builtin(workgroup_id) id: vec3u) {
    textureStore(totals, id, textureLoad(totals, id) + f32(id.x));
}

@texture(totals, r32float, 4, 1, 1)
@setup(add_x, 4, 1, 1)
@setup(add_x, 4, 1, 1)
@expects(6.0)
fn test_update_in_place() -> f32 {
    return textureLoad(totals, vec3u(3, 0, 0)).x;
}
