//! Every peer-frame decoder on mutants of a valid frame: prefixes, byte flips and fields at their most, under a cap.
const std = @import("std");
const wire = @import("fabric/wire.zig");
const packet = @import("fabric/packet.zig");
const stage = @import("fabric/stage/frame.zig");
const manifest = @import("fabric/manifest.zig");
const round = @import("cluster/round.zig");
const exchange = @import("cluster/exchange.zig");
const decoder = @import("fabric/decoder.zig");
const canon = @import("canon");
const t = std.testing;

/// What one decode may allocate: every frame here is a few hundred bytes, so a refusal costs far less.
const cap = 1 << 20;

const Cap = @import("fabric/tp/alloc_cap.zig").Cap;

/// The decoders, each over one candidate frame; an allocating one runs in an arena under `Cap`.
fn partMsg(begin: u32, end: u32) [4 + 8 + 8]u8 {
    var m: [4 + 8 + 8]u8 = @splat(0);
    std.mem.writeInt(u32, m[0..4], 1, .little);
    std.mem.writeInt(u32, m[4..8], begin, .little);
    std.mem.writeInt(u32, m[8..12], end, .little);
    return m;
}
const part_b = partMsg(2, 4);
const part_a = partMsg(0, 2);

/// A layer of 4 rows of 16 bytes: the handoff seed's frame carries rows 2..4 of it.
const frame_layer: manifest.Layer = .{ .index = 0, .kind = .attention, .shape = &.{ 4, 8 }, .dims = &.{ .block, .head_dim }, .dtype = .bfloat16 };

test "cluster exchange: a part off its own size's boundary is refused, one on it is taken" {
    var refused: std.heap.ArenaAllocator = .init(t.allocator);
    defer refused.deinit();
    // [1, 3) has the right 2-unit size but starts off a 2-unit boundary, so the tree cannot hold it
    const off = partMsg(1, 3);
    try t.expectError(error.Corrupt, exchange.decodeParts(refused.allocator(), &.{ &off, &part_b }, 2, 4));
    var taken: std.heap.ArenaAllocator = .init(t.allocator);
    defer taken.deinit();
    const parts = try exchange.decodeParts(taken.allocator(), &.{ &part_a, &part_b }, 2, 4);
    try t.expectEqual(@as(usize, 2), parts.len);
    try t.expectEqual(canon.Range{ .begin = 0, .end = 2 }, parts[0].range);
    try t.expectEqual(canon.Range{ .begin = 2, .end = 4 }, parts[1].range);
}
