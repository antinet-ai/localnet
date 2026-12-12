//! Weight-only projections, scalar and wide, reserve 128 threads on Metal; CUDA nvcc 13.0 is measured only on sm_121.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
pub const metal = blk: {
    var records: [2 * suffixes.len]limits.MetalLaunch = undefined;
    for (suffixes, 0..) |suffix, i| {
        records[i] = .{ .name = "weight-only tf_weight_only_projection" ++ suffix, .threads = 128, .tg_memory = 0, .reserved = 128 };
        records[suffixes.len + i] = .{ .name = "weight-only-wide tf_weight_only_wide" ++ suffix, .threads = 128, .tg_memory = 0, .reserved = 128 };
    }
    break :blk records;
};
