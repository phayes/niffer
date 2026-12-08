// Return a single value, vector, or array for niffer to compare with @expects.
// These tests have no lane argument, so each runs once per mode.
import examples::math::int::{div_ceil, gcd, clear_low_bits};

@expects(4u)
fn test_div_ceil_rounds_up() -> u32 {
    return div_ceil(10u, 3u);
}

// A vector checks several inputs in one test. niffer reports which component
// differs from @expects, making the failing case easy to find.
@expects(vec3u(3u, 0u, 1u))
fn test_div_ceil_edges() -> vec3u {
    return vec3u(div_ceil(9u, 3u), div_ceil(0u, 3u), div_ceil(1u, 1000u));
}

@expects(array(6u, 1u, 7u, 0u, 12u))
fn test_gcd() -> array<u32, 5> {
    return array(gcd(12u, 18u), gcd(7u, 9u), gcd(0u, 7u), gcd(0u, 0u), gcd(12u, 12u));
}

@expects(vec2<bool>(true))
fn test_clear_low_bits() -> vec2<bool> {
    return vec2(
        clear_low_bits(0xffu, 4u) == 0xf0u,
        clear_low_bits(37u, 0u) == 37u,
    );
}

// Tests can call ordinary helper functions. Without the test_ prefix, this
// least-common-multiple helper is not run as a test itself.
fn lcm(a: u32, b: u32) -> u32 {
    return a / gcd(a, b) * b;
}

@expects(36u)
fn test_lcm_helper() -> u32 {
    return lcm(12u, 18u);
}
