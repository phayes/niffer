// Maps a value from zero up to (but not including) `range` to a numbered bucket.
// Values outside that range are treated as `range - 1`. Both `range` and
// `bucket_count` must be nonzero, and their product must fit in u32.
public fn bucket_of(value: u32, range: u32, bucket_count: u32) -> u32 {
    let clamped = min(value, range - 1u);
    return clamped * bucket_count / range;
}
