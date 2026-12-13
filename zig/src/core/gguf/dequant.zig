//! GGUF blocks to floats on the CPU, sixteen weights at a time in element order: the reference the Metal kernels match.
const std = @import("std");
const Type = @import("reader.zig").Type;

fn half(b: []const u8, at: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[at..][0..2], .little))));
}

/// Q4_K's 6-bit scale and min of sub-block `j` (0..7).
pub fn scaleMin(s: []const u8, j: usize) [2]u8 {
    if (j < 4) return .{ s[j] & 63, s[j + 4] & 63 };
    return .{ (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4) };
}

/// Weights [16 * run, 16 * run + 16) of block `b` of type `ty`.
pub fn run16(ty: Type, b: []const u8, run: usize, out: *[16]f32) void {
    switch (ty) {
        .q4_0 => {
            const d = half(b, 0);
            for (out, 0..) |*o, j| {
                const v = b[2 + j];
                const q: i32 = if (run == 0) v & 15 else v >> 4;
                o.* = d * @as(f32, @floatFromInt(q - 8));
            }
        },
        .q8_0 => {
            const d = half(b, 0);
            for (out, 0..) |*o, j| o.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(b[2 + run * 16 + j]))));
        },
        .q4_k => {
            const d = half(b, 0);
            const dmin = half(b, 2);
            const c = run / 4;
            const hi = (run / 2) % 2;
            const part = run % 2;
            const sm = scaleMin(b[4..16], 2 * c + hi);
            const q = b[16 + c * 32 + part * 16 ..][0..16];
            for (out, 0..) |*o, j| {
                const v: f32 = @floatFromInt(if (hi == 0) q[j] & 15 else q[j] >> 4);
                o.* = d * @as(f32, @floatFromInt(sm[0])) * v - dmin * @as(f32, @floatFromInt(sm[1]));
            }
        },
        .q6_k => {
            const n = run / 8;
            const g = (run / 2) % 4;
            const part = run % 2;
            const ql = b[n * 64 ..];
            const qh = b[128 + n * 32 ..];
            const sc: f32 = @floatFromInt(@as(i8, @bitCast(b[192 + n * 8 + part + 2 * g])));
            const d = half(b, 208);
            for (out, 0..) |*o, j| {
                const l = part * 16 + j;
                const low: u8 = switch (g) {
                    0 => ql[l] & 15,
                    1 => ql[l + 32] & 15,
                    2 => ql[l] >> 4,
                    else => ql[l + 32] >> 4,
                };
                const high: u8 = (qh[l] >> @intCast(2 * g)) & 3;
                const q: i32 = @as(i32, low | (high << 4)) - 32;
                o.* = d * sc * @as(f32, @floatFromInt(q));
            }
        },
        .f32, .f16, .bf16 => unreachable, // whole values, not blocks
        _ => unreachable,
    }
}

const testing = std.testing;

test "gguf dequant: every 16-weight run equals the reference decoder's on random blocks" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Block = struct { hex: []const u8, values: []const f32 };
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, @embedFile("fixtures/blocks.json"), .{});
    for ([_]struct { []const u8, Type }{ .{ "q4_0", .q4_0 }, .{ "q8_0", .q8_0 }, .{ "q4_k", .q4_k }, .{ "q6_k", .q6_k } }) |kind| {
        for (doc.object.get(kind[0]).?.array.items) |item| {
            const blk: Block = .{ .hex = item.object.get("hex").?.string, .values = blk: {
                const vs = item.object.get("values").?.array.items;
                const out = try a.alloc(f32, vs.len);
                for (out, vs) |*o, v| o.* = @floatCast(v.float);
                break :blk out;
            } };
            const bytes = try a.alloc(u8, blk.hex.len / 2);
            _ = try std.fmt.hexToBytes(bytes, blk.hex);
            for (0..blk.values.len / 16) |run| {
                var got: [16]f32 = undefined;
                run16(kind[1], bytes, run, &got);
                for (got, blk.values[run * 16 ..][0..16]) |g, want| try testing.expectApproxEqRel(want, g, 1e-6);
            }
        }
    }
}
