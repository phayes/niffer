// Example library usage checked through `[compile] dirs`; niffer does not run it.
import basic::context::GROUP_SIZE;
import basic::math::div::div_ceil;
import package::common::scaled;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<storage, read_write> count: u32;

@compute @workgroup_size(GROUP_SIZE)
fn main(@builtin(local_invocation_index) lane: u32) {
    output[lane] = div_ceil(scaled(lane), GROUP_SIZE);
    if lane == 0u {
        count = GROUP_SIZE;
    }
}

@fragment
fn shade() -> @location(0) vec4f {
    return vec4f(1.0);
}
