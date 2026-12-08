// Returns `value / divisor`, rounded up. `divisor` must not be zero.
public fn div_ceil(value: u32, divisor: u32) -> u32 {
    return (value + divisor - 1u) / divisor;
}
