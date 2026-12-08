import basic::math::div::div_ceil;

@expects(4u)
fn test_rounds_up() -> u32 {
    return div_ceil(10u, 3u);
}

@expects(vec2<bool>(true))
fn test_exact_and_zero() -> vec2<bool> {
    return vec2(div_ceil(9u, 3u) == 3u, div_ceil(0u, 3u) == 0u);
}

@if(wide)
@expects(2u)
fn test_wide_only() -> u32 {
    return div_ceil(5u, 4u);
}
