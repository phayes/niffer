// @expects compares floating-point results exactly. These tests show when to
// use exact values, how to allow rounding error, and how modes select tests.
import examples::math::float::{length2, rotation, scale_shift};

// These results can be represented exactly as floats, so return the vector
// directly for niffer to compare with @expects.
@expects(vec4f(1.0, 2.5, -3.0, 0.0))
fn test_scale_shift_exact() -> vec4f {
    return scale_shift(vec4f(1.0, 2.0, -4.0, 0.0), 0.5, vec4f(0.5, 1.5, -1.0, 0.0));
}

// Return a matrix to check all its entries against @expects. Matrix
// constructors list columns; here they describe a rotation that changes nothing.
@expects(mat2x2f(vec2f(1.0, 0.0), vec2f(0.0, 1.0)))
fn test_rotation_by_zero() -> mat2x2f {
    return rotation(0.0);
}

// Allow a small rounding error by comparing inside the test and returning a
// boolean. @expects(true) then checks that every component is close enough.
@expects(true)
fn test_rotation_quarter_turn() -> bool {
    let v = rotation(1.5707963) * vec2f(1.0, 0.0);
    return all(abs(v - vec2f(0.0, 1.0)) <= vec2f(1e-6));
}

// With no @if restriction, this test runs in both configured modes and checks
// both versions of length2 using the same tolerance.
@expects(true)
fn test_length2_within_tolerance() -> bool {
    return abs(length2(vec2f(3.0, 4.0)) - 5.0) <= 1e-4;
}

@expects(0.0)
fn test_length2_of_zero() -> f32 {
    return length2(vec2f(0.0));
}

// @if selects tests as well as shader code. This tighter tolerance is checked
// only in the precise mode, where fast_math is disabled.
@if(!fast_math)
@expects(true)
fn test_length2_precise() -> bool {
    return abs(length2(vec2f(3.0, 4.0)) - 5.0) <= 2e-6;
}
