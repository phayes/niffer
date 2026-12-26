// Average the two neighbors along each of the X, Y and Z axes.
// At a boundary, use the edge value for any neighbor outside the volume.
public fn neighbor_average(tex: texture_3d<f32>, coord: vec3i) -> vec4f {
    let last = vec3i(textureDimensions(tex)) - 1;
    var sum = vec4f(0.0);
    for (var axis = 0; axis < 3; axis++) {
        var step = vec3i(0);
        step[axis] = 1;
        sum += textureLoad(tex, clamp(coord - step, vec3i(0), last), 0);
        sum += textureLoad(tex, clamp(coord + step, vec3i(0), last), 0);
    }
    return sum / 6.0;
}
