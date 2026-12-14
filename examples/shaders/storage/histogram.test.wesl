// Storage buffers hold data that setup steps can prepare for a test to read.
// Declare them in @group(1); @buffer creates fresh data for each test run,
// and @setup runs a GPU step before the test using those same buffers.
import examples::context::WORKGROUP_SIZE;
import examples::storage::histogram::bucket_of;

@group(1) @binding(0) var<storage, read_write> counts: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read> counts_view: array<u32>;
@group(1) @binding(2) var<storage, read_write> samples: array<u32>;

// Setup functions return nothing. Like tests, a u32 argument makes them run
// on every lane, so each lane writes its own sample here.
fn write_samples(lane: u32) {
    samples[lane] = lane * 7u;
}

fn count_samples(lane: u32) {
    atomicAdd(&counts[bucket_of(samples[lane], 7u * WORKGROUP_SIZE, 4u)], 1u);
}

// Repeated @setup steps run in order: first write samples, then count them.
// @buffer_view lets the test read the same counts buffer without atomic loads.
// Buffer sizes are in 32-bit words; reserve 256 samples for the largest workgroup.
@buffer(counts, 4u, 0u)
@buffer(samples, 256u, 0u)
@buffer_view(counts_view, counts)
@setup(write_samples)
@setup(count_samples)
@expects(true)
fn test_counts_add_up_to_lanes(lane: u32) -> bool {
    let total = counts_view[0] + counts_view[1] + counts_view[2] + counts_view[3];
    return total == WORKGROUP_SIZE;
}

// The third @buffer argument fills every word with the same starting value.
// Return an array to check all three words against @expects.
@buffer(samples, 3u, 0xdeadbeefu)
@expects(array(0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu))
fn test_fill_value() -> array<u32, 3> {
    return array(samples[0], samples[1], samples[2]);
}

@expects(vec4u(0u, 1u, 3u, 3u))
fn test_bucket_of() -> vec4u {
    return vec4u(bucket_of(0u, 100u, 4u), bucket_of(25u, 100u, 4u), bucket_of(99u, 100u, 4u), bucket_of(500u, 100u, 4u));
}

// Four workgroups contribute to the same histogram. Each group sends
// half its lanes (rounded up) to its own bucket and the rest to the next.
fn count_neighbors(lane: u32, @builtin(workgroup_id) id: vec3u,
                   @builtin(num_workgroups) grid: vec3u) {
    let group = id.x + grid.x * id.y;
    let bucket = (group + lane % 2u) % 4u;
    atomicAdd(&counts[bucket], 1u);
}

// Check each bucket in its own workgroup after all increments finish.
@buffer(counts, 4u, 0u)
@buffer_view(counts_view, counts)
@setup(count_neighbors, 2, 2, 1)
@dispatch(4, 1, 1)
@expects(true)
fn test_shared_histogram(@builtin(workgroup_id) id: vec3u) -> bool {
    return counts_view[id.x] == WORKGROUP_SIZE;
}
