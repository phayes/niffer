import package::context::WORKGROUP_SIZE;

// Space for up to 256 lanes. Keep configured workgroup sizes at or below this limit.
const MAX_LANES: u32 = 256u;

var<workgroup> scan_scratch: array<u32, MAX_LANES>;

// Adds the values from lane 0 through this lane, including this lane's value.
// All lanes must call this together, each passing its own index. Any branch
// containing the call must be taken by every lane.
public fn inclusive_scan(lane: u32, value: u32) -> u32 {
    scan_scratch[lane] = value;
    workgroupBarrier();

    // Add the partial sum from 1, then 2, then 4 lanes back, and so on.
    for (var offset = 1u; offset < WORKGROUP_SIZE; offset <<= 1u) {
        var earlier = 0u;
        if lane >= offset {
            earlier = scan_scratch[lane - offset];
        }
        workgroupBarrier();
        scan_scratch[lane] += earlier;
        workgroupBarrier();
    }
    return scan_scratch[lane];
}

// Adds all lanes' values and returns the same total to every lane.
// All lanes must call this together, each passing its own index.
public fn workgroup_sum(lane: u32, value: u32) -> u32 {
    _ = inclusive_scan(lane, value);
    let total = scan_scratch[WORKGROUP_SIZE - 1u];

    // Wait for every lane to read the total before another call overwrites it.
    workgroupBarrier();
    return total;
}
