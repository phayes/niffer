import basic::context::GROUP_SIZE;

var<workgroup> total: atomic<u32>;

// Every lane sees the sum of all lane indices.
@expects(true)
fn test_lane_sum(lane: u32) -> bool {
    atomicAdd(&total, lane);
    workgroupBarrier();
    return atomicLoad(&total) == GROUP_SIZE * (GROUP_SIZE - 1u) / 2u;
}
