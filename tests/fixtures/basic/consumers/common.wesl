// Other shaders in this directory import this helper as `package::common::scaled`.
@if(wide) const SCALE: u32 = 4u;
@if(!wide) const SCALE: u32 = 2u;

public fn scaled(value: u32) -> u32 {
    return value * SCALE;
}
