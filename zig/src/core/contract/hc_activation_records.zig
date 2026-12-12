//! Scalar HC activations reserve 256 threads; nvcc 13.0 CUDA resources are measured only on sm_121.
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail" };
pub const metal = blk: {
    var records: [suffixes.len * 2]limits.MetalLaunch = undefined;
    for (suffixes, 0..) |suffix, i| records[i] = .{ .name = "hc-activation qwen4_hc_activation" ++ suffix, .threads = 256, .tg_memory = 0, .reserved = 256 };
    for (suffixes, 0..) |suffix, i| records[i + suffixes.len] = .{ .name = "hc-pointwise qwen4_hc_pointwise" ++ suffix, .threads = 256, .tg_memory = 0, .reserved = 256 };
    break :blk records;
};
