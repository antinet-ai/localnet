//! Real HC adapters execute their scalar source body through owned recording Metal and CUDA boundaries.
const std = @import("std");
const metal = @import("metal");
const core = @import("core");
const h = core.hc_activation;
const M = core.hc_activation_metal_adapter(h, metal);
extern fn tf_hc_activation_cpu([*]const u16, [*]u16, c_int, c_int, c_int, c_int, c_int) void;
const T = std.testing;
fn mv(b: []u16) M.View {
    return .{ .buffer = .{ .bytes = std.mem.sliceAsBytes(b) }, .len = b.len * 2 };
}
test "HC launch: real Metal bindings, exact aliases, context refusal and constructor prefix cleanup" {
    const text = try M.source(T.allocator, @embedFile("../../kernels/metal/core/weight_only.h"), @embedFile("../../kernels/metal/core/hc_activation.h"), @embedFile("../../kernels/metal/core/hc_activation.metal"), true);
    defer T.allocator.free(text);
    var k = try M.Kernels.load(.{}, text, true);
    var x: [257]u16 = @splat(0x3f80);
    var y: [257]u16 = @splat(0xffff);
    const p: h.Params = .{ .rows = 1, .cols = 257, .streams = 4, .injection = 1 };
    try k.encode(.{}, p, mv(&x), mv(&y));
    for (y) |v| try T.expectEqual(@as(u16, 0x3f90), v);
    try T.expectEqual(@as(usize, 256), metal.threads.width);
    try T.expectEqual(@as(usize, 2), metal.groups.width);
    const n = metal.calls;
    try T.expectError(error.HcActivationContext, k.encode(.{ .owner = 2 }, p, mv(&x), mv(&y)));
    try T.expectEqual(n, metal.calls);
    const short: h.Params = .{ .rows = 1, .cols = 256, .streams = 4, .injection = 0 };
    try T.expectError(error.HcActivationAlias, k.encode(.{}, short, mv(&x), mv(x[1..])));
    try k.encode(.{}, p, mv(&x), mv(&x));
    k.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
    for (0..4) |i| {
        metal.fail_pipe = i;
        try T.expectError(error.PlantedPipelineFailure, M.Kernels.load(.{}, text, true));
        try T.expectEqual(@as(usize, 0), metal.live);
    }
    metal.fail_pipe = null;
    try T.expectError(error.HcActivationSource, M.source(T.allocator, "", "", "", false));
}
