//! GGUF projections on Metal, the blocks read where the file put them: row kernels up to 16 input rows, tiles beyond.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
pub const Type = @import("gguf_tensor.zig").Kind;
pub const types = [_]Type{ .q4_0, .q8_0, .q4_k, .q6_k };
const rr_values = [_]u32{ 1, 2, 4, 8 };
const mw_shapes = [_][2]u32{ .{ 1, 1 }, .{ 2, 1 }, .{ 4, 1 }, .{ 1, 2 }, .{ 2, 2 }, .{ 4, 2 } };
/// Input rows the row kernels take before the tiles do.
pub const row_limit = 16;
/// The window kernel's W tiles a simdgroup and simdgroups a threadgroup.
const window_nt = 4;
const window_sgs = 8;

pub const Args = extern struct { k: i32, n: i32, r: i32, ld: i32 };
pub const EmbedArgs = extern struct { rows: u32, width: u32 };

/// An [n, k] GGUF matrix: rows of k / QK blocks, back to back from `off`.
pub const Matrix = struct { ty: Type, buf: mtl.Buffer, off: usize, n: usize, k: usize };

pub fn supported(ty: Type) bool {
    return std.mem.indexOfScalar(Type, &types, ty) != null;
}

pub const Pipelines = struct {
    device: mtl.Device,
    lib: mtl.Library,
    mv: [types.len][rr_values.len]?mtl.Pipeline = @splat(@splat(null)),
    mm: [types.len]?mtl.Pipeline = @splat(null),
    mw: [types.len][mw_shapes.len]?mtl.Pipeline = @splat(@splat(null)),
    embed: [types.len]?mtl.Pipeline = @splat(null),

    pub fn load(device: mtl.Device) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        return .{ .device = device, .lib = try mtl.Library.fromSource(device, sources.core_gguf_qmm, mtl.CompileOptions.mlx()) };
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.mv) |a| for (a) |x| if (x) |y| y.deinit();
        for (p.mm) |x| if (x) |y| y.deinit();
        for (p.mw) |a| for (a) |x| if (x) |y| y.deinit();
        for (p.embed) |x| if (x) |y| y.deinit();
        p.lib.deinit();
    }

    fn build(p: *Pipelines, slot: *?mtl.Pipeline, comptime fmt: []const u8, args: anytype) !mtl.Pipeline {
        if (slot.*) |x| return x;
        var name: [48]u8 = undefined;
        const z = try std.fmt.bufPrint(&name, fmt ++ "\x00", args);
        slot.* = try mtl.Pipeline.init(p.device, p.lib, name[0 .. z.len - 1 :0], false);
        return slot.*.?;
    }

    fn index(ty: Type) !usize {
        return std.mem.indexOfScalar(Type, &types, ty) orelse error.UnsupportedGgufType;
    }
};

/// y[r * ld + j] = x[r] · W[j] for `rows` bf16 input rows of k, written as bf16.
pub fn encode(e: mtl.ComputeEncoder, p: *Pipelines, m: Matrix, x: mtl.Buffer, x_off: usize, rows: usize, y: mtl.Buffer, y_off: usize, ld: usize) !void {
    const t = try Pipelines.index(m.ty);
    if (m.n == 0 or m.k == 0 or m.k % 256 != 0 and (m.ty == .q4_k or m.ty == .q6_k) or m.k % 32 != 0) return error.UnsupportedGgufShape;
    if (rows == 0 or ld < m.n or m.n > std.math.maxInt(i32) or m.k > std.math.maxInt(i32) or rows > std.math.maxInt(i32)) return error.UnsupportedGgufShape;
    const args = Args{ .k = @intCast(m.k), .n = @intCast(m.n), .r = @intCast(rows), .ld = @intCast(ld) };
    e.setBuffer(x, x_off, 0);
    e.setBuffer(m.buf, m.off, 1);
    e.setValue(args, 2);
    e.setBuffer(y, y_off, 3);
    if (rows > row_limit) {
        e.setPipeline(try p.build(&p.mm[t], "tf_gg_mm_{t}", .{m.ty}));
        e.dispatchGroups(.{ .width = (m.n + 63) / 64, .height = (rows + 31) / 32 }, .{ .width = 128 });
        return;
    }
    if (rows > 1) {
        // windows: the weights decoded once for every row on 8 x 8 matrices; NT W tiles a simdgroup, RT X tiles
        const nt: u32 = window_nt;
        const rt: u32 = if (rows <= 8) 1 else 2;
        const si = for (mw_shapes, 0..) |sh, i| {
            if (sh[0] == nt and sh[1] == rt) break i;
        } else unreachable;
        e.setPipeline(try p.build(&p.mw[t][si], "tf_gg_mw_{t}_{d}_{d}", .{ m.ty, nt, rt }));
        e.dispatchGroups(.{ .width = (m.n + 8 * nt - 1) / (8 * nt), .height = (rows + 8 * rt - 1) / (8 * rt) }, .{ .width = window_sgs * 32 });
        return;
    }
    const rr: u32 = if (rows == 1) 1 else if (rows == 2) 2 else if (rows <= 4) 4 else 8;
    const ri = std.mem.indexOfScalar(u32, &rr_values, rr).?;
    e.setPipeline(try p.build(&p.mv[t][ri], "tf_gg_mv_{t}_{d}", .{ m.ty, rr }));
    e.dispatchGroups(.{ .width = (m.n + 7) / 8, .height = (rows + rr - 1) / rr }, .{ .width = 64 });
}

/// The embedding rows of `rows` token ids at `ids` into the bf16 rows of `out`, m's k wide.
pub fn embed(e: mtl.ComputeEncoder, p: *Pipelines, m: Matrix, ids: mtl.Buffer, ids_off: usize, rows: usize, out: mtl.Buffer, out_off: usize) !void {
    const t = try Pipelines.index(m.ty);
    e.setPipeline(try p.build(&p.embed[t], "tf_gg_embed_{t}", .{m.ty}));
    e.setBuffer(ids, ids_off, 0);
    e.setBuffer(m.buf, m.off, 1);
    e.setValue(EmbedArgs{ .rows = @intCast(rows), .width = @intCast(m.k) }, 2);
    e.setBuffer(out, out_off, 3);
    e.dispatchThreads(.{ .width = m.k / 16, .height = rows }, .{ .width = 64 });
}

const testing = std.testing;
const dequant = @import("gguf/dequant.zig");

fn bf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn fromBf16(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

/// Random blocks of `ty` with sane f16 scales, for an [n, k] matrix.
fn randomBlocks(ty: Type, bytes: []u8, rnd: std.Random) void {
    const blk = ty.block();
    rnd.bytes(bytes);
    var at: usize = 0;
    while (at < bytes.len) : (at += blk.bytes) {
        const b = bytes[at..][0..blk.bytes];
        const d: u16 = @bitCast(@as(f16, @floatCast(0.002 + rnd.float(f32) * 0.02)));
        const m: u16 = @bitCast(@as(f16, @floatCast(0.002 + rnd.float(f32) * 0.02)));
        switch (ty) {
            .q4_0, .q8_0 => std.mem.writeInt(u16, b[0..2], d, .little),
            .q4_k => {
                std.mem.writeInt(u16, b[0..2], d, .little);
                std.mem.writeInt(u16, b[2..4], m, .little);
            },
            .q6_k => std.mem.writeInt(u16, b[208..210], d, .little),
            else => unreachable,
        }
    }
}

test "gguf qmm: rows, tiles and embedding rows match the CPU reference for every type" {
    if (comptime !@hasDecl(mtl.Device, "init")) return error.SkipZigTest;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var p = try Pipelines.load(device);
    defer p.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var prng = std.Random.DefaultPrng.init(0x66_75_66);
    const rnd = prng.random();
    const n = 76;
    const k = 512;
    for (types) |ty| {
        const blk = ty.block();
        const wbytes = n * (k / blk.values) * blk.bytes;
        const w = try device.buffer(wbytes, mtl.ResourceOptions.shared);
        defer w.deinit();
        randomBlocks(ty, w.contents()[0..wbytes], rnd);
        // the reference: W dequantized on the CPU
        const ref = try testing.allocator.alloc(f32, n * k);
        defer testing.allocator.free(ref);
        for (0..n) |row| for (0..k / 16) |run| {
            const e = run * 16;
            const b = w.contents()[row * (k / blk.values) * blk.bytes + (e / blk.values) * blk.bytes ..][0..blk.bytes];
            run16Into(ty, b, (e % blk.values) / 16, ref[row * k + e ..][0..16]);
        };
        for ([_]usize{ 1, 2, 3, 5, 8, 13, 16, 40 }) |rows| {
            const x = try device.buffer(rows * k * 2, mtl.ResourceOptions.shared);
            defer x.deinit();
            for (x.slice(u16, rows * k)) |*v| v.* = bf16(rnd.float(f32) * 2 - 1);
            const y = try device.buffer(rows * (n + 8) * 2, mtl.ResourceOptions.shared);
            defer y.deinit();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            try encode(enc, &p, .{ .ty = ty, .buf = w, .off = 0, .n = n, .k = k }, x, 0, rows, y, 0, n + 8);
            enc.end();
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            const xs = x.slice(u16, rows * k);
            const ys = y.slice(u16, rows * (n + 8));
            for (0..rows) |r| for (0..n) |j| {
                var want: f64 = 0;
                var mag: f64 = 0;
                for (0..k) |i| {
                    const prod = @as(f64, fromBf16(xs[r * k + i])) * ref[j * k + i];
                    want += prod;
                    mag += @abs(prod);
                }
                const got = fromBf16(ys[r * (n + 8) + j]);
                // bf16 output, and half tiles beyond 16 rows: within a few ulps of bf16 of the sum's magnitude
                const rel: f64 = if (rows > row_limit) 4e-3 else 1e-2;
                const tol = mag * rel / @sqrt(@as(f64, k)) + 1e-2 * @abs(want);
                if (@abs(got - want) > tol) {
                    std.debug.print("{t} rows {d} r {d} j {d}: got {d} want {d} tol {d}\n", .{ ty, rows, r, j, got, want, tol });
                    return error.TestUnexpectedResult;
                }
            };
        }
        // embedding rows: exact to bf16 of the half the kernel computes
        const ids = try device.buffer(3 * 4, mtl.ResourceOptions.shared);
        defer ids.deinit();
        @memcpy(ids.slice(u32, 3), &[_]u32{ 5, 0, 71 });
        const out = try device.buffer(3 * k * 2, mtl.ResourceOptions.shared);
        defer out.deinit();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        try embed(enc, &p, .{ .ty = ty, .buf = w, .off = 0, .n = n, .k = k }, ids, 0, 3, out, 0);
        enc.end();
        cb.commit();
        cb.wait();
        for ([_]u32{ 5, 0, 71 }, 0..) |id, r| for (0..k) |i| {
            const want = ref[id * k + i];
            const got = fromBf16(out.slice(u16, 3 * k)[r * k + i]);
            try testing.expectApproxEqAbs(want, got, @abs(want) * 1e-2 + 1e-4);
        };
    }
}

fn run16Into(ty: Type, b: []const u8, run: usize, out: []f32) void {
    var v: [16]f32 = undefined;
    dequant.run16(ty, b, run, &v);
    @memcpy(out[0..16], &v);
}
