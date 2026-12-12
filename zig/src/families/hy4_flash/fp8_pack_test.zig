//! Host tests for W8A16 CUDA weight packing: qmmf BF16/FP8G shares, horizontal concat, and TP=1/2/4 FP8 experts.
const std = @import("std");
const core = @import("core");
const weights = @import("fp8_weights.zig");
const partition = @import("fp8_partition.zig");
const pack_mod = @import("fp8_pack.zig");

const testing = std.testing;
const Tensor = core.checkpoint.Tensor;

fn tensor(dtype: core.safetensors.DType, shape: []const usize, bytes: []const u8) Tensor {
    var t: Tensor = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .bytes = bytes };
    @memcpy(t.shape[0..shape.len], shape);
    return t;
}

fn fill(bytes: []u8, seed: u8) void {
    for (bytes, 0..) |*b, i| b.* = @truncate(i *% 131 +% seed);
}

fn bf16Bits(v: f32) u16 {
    return core.quant.convert.bf16(v);
}

fn bf16Val(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

test "projection packing refuses empty parts, unaligned slices, mixed formats, and non-finite scales" {
    const a = testing.allocator;
    var w: [256 * 128]u16 = @splat(0);
    var c: [256 * 128]u8 = @splat(0);
    var s: [2]u16 = @splat(0x3f80);
    const b: weights.Proj = .{ .bf16 = tensor(.bf16, &.{ 256, 128 }, std.mem.sliceAsBytes(&w)) };
    const f: weights.Proj = .{ .fp8 = .{ .weight = tensor(.f8_e4m3, &.{ 256, 128 }, &c), .scale_inv = tensor(.bf16, &.{ 2, 1 }, std.mem.sliceAsBytes(&s)) } };
    const all: partition.Share = .{ .lo = 0, .len = 128 };
    try testing.expectError(error.UnexpectedTensor, pack_mod.pack(a, &.{}, all));
    try testing.expectError(error.SplitNotOnBlocks, pack_mod.pack(a, &.{.{ .proj = b, .rows = all }}, .{ .lo = 32, .len = 64 }));
    try testing.expectError(error.SplitOutOfRange, pack_mod.pack(a, &.{.{ .proj = b, .rows = .{ .lo = 200, .len = 128 } }}, all));
    try testing.expectError(error.UnexpectedTensor, pack_mod.pack(a, &.{ .{ .proj = b, .rows = all }, .{ .proj = f, .rows = all } }, all));
    try testing.expectError(error.SplitNotOnBlocks, pack_mod.pack(a, &.{ .{ .proj = f, .rows = .{ .lo = 0, .len = 96 } }, .{ .proj = f, .rows = all } }, all));
    s[1] = 0x7fc0; // BF16 quiet NaN
    try testing.expectError(error.UnsupportedQuantization, pack_mod.pack(a, &.{.{ .proj = f, .rows = all }}, all));
    s[1] = 0x7f80; // BF16 +Inf
    try testing.expectError(error.UnsupportedQuantization, pack_mod.pack(a, &.{.{ .proj = f, .rows = all }}, all));
}
