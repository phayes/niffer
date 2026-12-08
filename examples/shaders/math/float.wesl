// Returns the length of a 2D vector. The fast_math version uses an inverse
// square root, so allow for rounding differences when checking its result.
@if(fast_math)
public fn length2(v: vec2f) -> f32 {
    let d = dot(v, v);
    return select(d * inverseSqrt(d), 0.0, d == 0.0);
}

// Without fast_math, calculate the vector length using a square root.
@else
public fn length2(v: vec2f) -> f32 {
    return sqrt(dot(v, v));
}

// Multiply this matrix by a 2D vector to rotate it counterclockwise.
// The angle is in radians: about 1.5707963 gives a quarter turn.
public fn rotation(angle: f32) -> mat2x2f {
    let c = cos(angle);
    let s = sin(angle);
    return mat2x2f(vec2f(c, s), vec2f(-s, c));
}

// Multiplies each component of `a` by `t`, then adds the matching component of `b`.
public fn scale_shift(a: vec4f, t: f32, b: vec4f) -> vec4f {
    return a * t + b;
}
