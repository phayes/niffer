// A u32 argument makes a test run on every GPU lane and receives its index,
// starting at zero. niffer repeats these tests at the configured workgroup
// sizes and checks that every lane returns the value in @expects.
import examples::context::WORKGROUP_SIZE;
import examples::workgroup::scan::{inclusive_scan, workgroup_sum};

@expects(true)
fn test_scan_of_ones_counts_lanes(lane: u32) -> bool {
    return inclusive_scan(lane, 1u) == lane + 1u;
}

@expects(true)
fn test_scan_of_lane_indices(lane: u32) -> bool {
    return inclusive_scan(lane, lane) == lane * (lane + 1u) / 2u;
}

// Return two comparisons per lane. If either fails, niffer identifies both
// the lane and the vector component that differs from @expects.
@expects(vec2<bool>(true))
fn test_sum_matches_on_every_lane(lane: u32) -> vec2<bool> {
    let ones = workgroup_sum(lane, 1u);
    let doubled = workgroup_sum(lane, 2u * lane);
    return vec2(ones == WORKGROUP_SIZE, doubled == WORKGROUP_SIZE * (WORKGROUP_SIZE - 1u));
}

// All lanes share this counter. Workgroup memory starts at zero for each test
// run, so earlier tests cannot leave arrivals behind.
var<workgroup> arrivals: atomic<u32>;

@expects(true)
fn test_every_lane_arrives(lane: u32) -> bool {
    atomicAdd(&arrivals, 1u);
    workgroupBarrier();
    return atomicLoad(&arrivals) == WORKGROUP_SIZE;
}
