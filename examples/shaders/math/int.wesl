// Divides `value` by `divisor`, rounding up to a whole number.
// Use a nonzero divisor and values where `value + divisor - 1` fits in u32.
public fn div_ceil(value: u32, divisor: u32) -> u32 {
    return (value + divisor - 1u) / divisor;
}

// Returns the largest whole number that divides both inputs without a
// remainder. If both inputs are zero, returns zero.
public fn gcd(a: u32, b: u32) -> u32 {
    var x = a;
    var y = b;
    while y != 0u {
        let r = x % y;
        x = y;
        y = r;
    }
    return x;
}

// Clears the lowest `count` binary digits of `value`, leaving the rest alone.
// Use a count from 0 to 31.
public fn clear_low_bits(value: u32, count: u32) -> u32 {
    return value & ~((1u << count) - 1u);
}
