//! Real backend wrappers, metadata ABI and constructor cleanup run through owned recording device tables.
const std = @import("std");
const metal = @import("metal");
const wo = @import("core").weight_only;
const M = @import("metal_projection");
extern fn tf_weight_only_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int) void;
extern fn tf_weight_only_fast_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int, c_int) void;
extern fn tf_weight_only_argmax_cuda_fused_cpu([*]const u16, [*]const u8, [*]i32, wo.Params, c_int) void;
const T = std.testing;
fn mv(bytes: []u8) M.View {
    return .{ .buffer = .{ .bytes = bytes }, .len = bytes.len };
}
test "weight-only launch: Metal real encoder path and constructor prefix cleanup" {
    const a = T.allocator;
    const text = try M.source(a, @embedFile("../../kernels/metal/core/weight_only.h"), (@embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal")), true);
    defer a.free(text);
    var k = try M.Kernels.load(.{}, text, true);
    var x: [64]u16 = @splat(0);
    x[0] = 0x3f81;
    var w: [64]u8 = @splat(0);
    w[0] = 0x38;
    var dummy: [1]u8 = @splat(0);
    var out: [1]u16 = @splat(0);
    const p: wo.Params = .{ .rows = 1, .n = 1, .k = 64, .format = .fp8, .group = 64, .scale_kind = .bf16 };
    const xv = mv(std.mem.sliceAsBytes(&x));
    const wv = mv(&w);
    const sv = mv(&dummy);
    const ov = mv(std.mem.sliceAsBytes(&out));
    try k.encode(.{}, p, xv, wv, sv, sv, ov);
    try T.expectEqual(@as(u16, 0x3f81), out[0]);
    try T.expectEqual(@as(usize, 128), metal.threads.width);
    const count = metal.calls;
    try T.expectError(error.WeightOnlyAlias, k.encode(.{}, p, xv, wv, sv, sv, xv));
    try T.expectError(error.WeightOnlyContext, k.encode(.{ .owner = 2 }, p, xv, wv, sv, sv, ov));
    try T.expectEqual(count, metal.calls);
    k.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
    metal.fail_pipe = 2;
    try T.expectError(error.PlantedPipelineFailure, M.Kernels.load(.{}, text, true));
    metal.fail_pipe = null;
    try T.expectEqual(@as(usize, 0), metal.live);
}
