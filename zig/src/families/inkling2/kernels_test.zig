//! Inkling 2's attention plan without a GPU: tiles, chunks, rings, scratch and the launches a fake driver records.
const std = @import("std");
const k = @import("kernels.zig");
const t = std.testing;

test "inkling2 kernels: tiles cover each segment's (row, head) pairs, a tile never spans two streams" {
    var out: [16]k.Tile = undefined;
    const segs = [_]k.Seg{ .{ .row0 = 0, .n = 11, .p0 = 0, .off = 0 }, .{ .row0 = 11, .n = 1, .p0 = 900, .off = 1 << 20 } };
    const n = try k.tiles(&segs, 6, &out);
    try t.expectEqual(@as(usize, 3), n);
    try t.expectEqual(k.Tile{ .seg = 0, .m0 = 0 }, out[0]);
    try t.expectEqual(k.Tile{ .seg = 0, .m0 = 64 }, out[1]);
    try t.expectEqual(k.Tile{ .seg = 1, .m0 = 0 }, out[2]);
    try t.expectError(error.TooManyTiles, k.tiles(&segs, 6, out[0..2]));
    try t.expectEqual(@as(usize, 192), k.tileCount(2048, 6));
}

test "inkling2 kernels: chunks and scratch at the context targets (1M x 1 and 8 x 128K)" {
    try t.expectEqual(@as(u32, 64), k.chunks(1048575, k.global_chunk));
    try t.expectEqual(@as(u32, 8), k.chunks(131071, k.global_chunk));
    try t.expectEqual(@as(u32, 4), k.chunks(1023, k.sliding_chunk));
    // one decode row at 1M on a rank of 24 heads: 64 chunks of partials, 3.2 MiB
    try t.expectEqual(@as(usize, 24 * 64 * 520), k.partialBytes(1, 24, 64));
    // a 2,048-row prompt chunk at 1M depth: 1.6 GB of partials, 100 MiB of table
    try t.expectEqual(@as(usize, 1635778560), k.partialBytes(2048, 24, 64));
    try t.expectEqual(@as(usize, 100663296), k.tableBytes(2048, 24));
    const s = k.Layer.sliding(1024, 2048);
    try t.expectEqual(@as(u32, 3072), s.ring);
    try t.expect(s.ring % k.tile_keys == 0 and s.ring >= 1024 + 2048 - 1);
    try t.expectEqual(@as(u32, 1048576), k.Layer.global(1048576).ring);
    try t.expectEqual(@as(u32, 131136), k.Layer.global(131073).ring);
}

test "inkling2 kernels: the loader type-checks in a build with kernels" {
    _ = &k.Kernels.load;
    _ = &k.Kernels.unload;
}

test "inkling2 kernels: a stream's caches are 256 bytes a key head and token" {
    try t.expectEqual(@as(usize, 1048576 * 4 * 256), k.Layer.global(1048576).cacheBytes(4));
    try t.expectEqual(k.Layer.sliding(1024, 2048).cacheBytes(4), 3072 * 4 * 256);
}

test "inkling2 kernels: sliding partials are a row's window at any depth, a tile's launch a fixed chunk count" {
    const sl = k.Layer.sliding(1024, 1);
    try t.expectEqual(@as(u32, 5), k.slotsFor(sl, 1048576)); // keys pos-1023..pos touch at most 5 chunks of 256
    try t.expectEqual(@as(u32, 6), k.tileChunks(6, sl)); // a tile's 12 rows and their windows: 6 chunks
    try t.expectEqual(@as(u32, 64), k.slotsFor(k.Layer.global(1048576), 1048576));
    try t.expectEqual(@as(u32, 8), k.slotsFor(k.Layer.global(131072), 131072));
}

/// A call's sliding stores as tf_ink2_attn makes them: each slot the merge reads once; returns the old strays.
fn slidingStores(a: std.mem.Allocator, p0: usize, n: usize) !usize {
    const group = 6;
    const l = k.Layer.sliding(1024, 2048);
    const stride: usize = k.slotsFor(l, 1); // 5 below 81,920: a stray store lands on a neighbour (row, head)'s slots
    const count = try a.alloc(u8, n * group * stride);
    defer a.free(count);
    @memset(count, 0);
    var tl: [256]k.Tile = undefined;
    const segs = [_]k.Seg{.{ .row0 = 0, .n = @intCast(n), .p0 = @intCast(p0), .off = 0 }};
    var stray: usize = 0;
    for (tl[0..try k.tiles(&segs, group, &tl)]) |tile| {
        const m0: usize = @intCast(tile.m0);
        const m_last = @min(m0 + 63, n * group - 1);
        const first = p0 + m0 / group;
        const hi = p0 + m_last / group;
        for (0..k.tileChunks(group, l)) |z| {
            const c = k.tileChunk(l, first, z);
            if (c * l.chunk > hi or c * l.chunk + l.chunk - 1 < (first + 1) -| l.window) continue;
            for (m0..m_last + 1) |mr| {
                const pos = p0 + mr / group;
                const raw = @as(isize, @intCast(c)) - @as(isize, @intCast(((pos + 1) -| l.window) / l.chunk));
                if (raw < 0 or raw >= stride) stray += 1;
                const s = k.partialSlot(l, c, pos) orelse continue;
                try t.expect(s < stride);
                count[mr * stride + s] += 1;
            }
        }
    }
    for (0..n * group) |mr| {
        const pos = p0 + mr / group;
        const read = pos / l.chunk - ((pos + 1) -| l.window) / l.chunk + 1; // the merge folds slots 0..read-1
        for (0..stride) |s| try t.expectEqual(@as(u8, @intFromBool(s < read)), count[mr * stride + s]);
    }
    return stray;
}

test "inkling2 kernels: sliding stores stay in their own slots for windows that straddle a chunk edge" {
    const a = t.allocator;
    // the drafted check's long text: 8-row windows at 2,296..2,302 (a window's first keys cross chunk 5's edge)
    try t.expectEqual(@as(usize, 0), try slidingStores(a, 2295, 8));
    try t.expect(try slidingStores(a, 2300, 8) > 0);
    try t.expect(try slidingStores(a, 2296, 8) > 0);
    var p0: usize = 0;
    while (p0 < 4400) : (p0 += 1) for (1..9) |n| {
        _ = try slidingStores(a, p0, n);
    };
    for ([_]usize{ 0, 2048, 4096 }) |at| _ = try slidingStores(a, at, 2048);
}
