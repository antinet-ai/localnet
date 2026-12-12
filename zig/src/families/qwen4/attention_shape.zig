//! Qwen4 attention geometry and the buffer sizes its QSA kernels need.
const std = @import("std");
const cfg = @import("config.zig");
const wo = @import("core").weight_only;
pub const Geometry = struct {
    heads: usize,
    kv: usize,
    index_heads: usize,
    index_dim: usize,
    rotary: usize,
    ratio: usize,
    top: usize,
    pub fn of(c: *const cfg.Config, p: *cfg.Problem) !Geometry {
        if (c.head_dim != 256) return p.reject("head_dim");
        if (c.heads / c.kv_heads > 16) return p.reject("num_key_value_heads");
        if (c.index_dim != 128) return p.reject("indexer_head_dim");
        if (c.index_heads > 8) return p.reject("indexer_n_heads");
        if (c.index_ratio > 1024) return p.reject("indexer_compress_ratio");
        const out: Geometry = .{ .heads = c.heads, .kv = c.kv_heads, .index_heads = c.index_heads, .index_dim = c.index_dim, .rotary = c.rotary, .ratio = c.index_ratio, .top = c.index_budget / c.index_ratio };
        try out.validate();
        return out;
    }
    pub fn validate(g: Geometry) !void {
        if (g.heads == 0 or g.kv == 0 or g.heads % g.kv != 0 or g.heads / g.kv > 16 or g.index_heads == 0 or g.index_heads > 8 or g.index_dim != 128 or g.rotary > 128 or g.rotary % 2 != 0 or g.ratio == 0 or g.ratio > 1024 or g.top == 0) return error.Qwen4AttentionShape;
        if (g.heads > std.math.maxInt(c_int) / 512 or g.kv > std.math.maxInt(c_int) / 256) return error.Qwen4AttentionShape;
        _ = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
    pub fn projectionWidth(g: Geometry) usize {
        return 2 * (g.heads + g.kv) * 256 + (g.index_heads + 1) * g.index_dim;
    }
    pub fn ids(g: Geometry) !usize {
        return std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio);
    }
};
pub const Call = struct { rows: usize, start: usize, capacity: usize, eps: f32, gate: bool = true };
pub const Sizes = struct { bytes: [23]usize, score_stride: usize, chunks: usize, sparse: bool };
fn mul(values: []const usize) !usize {
    var n: usize = 1;
    for (values) |v| n = try std.math.mul(usize, n, v);
    return n;
}
pub fn sizes(g: Geometry, p: Call) !Sizes {
    return sized(g, p, true);
}
/// Metal retains its existing capacity-sized buffers and unconditional selection dispatch.
pub fn capacitySizes(g: Geometry, p: Call) !Sizes {
    return sized(g, p, false);
}
fn sized(g: Geometry, p: Call, live_context: bool) !Sizes {
    try g.validate();
    if (p.rows == 0 or p.rows > 8192 or p.capacity == 0 or p.start > p.capacity or p.rows > p.capacity - p.start or p.capacity > std.math.maxInt(c_int) or !std.math.isFinite(p.eps) or p.eps <= 0) return error.Qwen4AttentionShape;
    const live = if (live_context) p.start + p.rows else p.capacity;
    const stride = @max(@as(usize, 1), live / g.ratio);
    if (try mul(&.{ p.rows, g.projectionWidth() }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    if (try mul(&.{ p.rows, g.heads, 256 }) > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const limit = try std.math.add(usize, try std.math.mul(usize, g.top, g.ratio), g.ratio - 1);
    const sparse = !live_context or live > limit;
    const chunks = (try std.math.add(usize, @min(live, limit), 511)) / 512;
    const idw = try g.ids();
    if (idw > std.math.maxInt(c_int) or g.projectionWidth() > std.math.maxInt(c_int) or g.top > std.math.maxInt(c_int)) return error.Qwen4AttentionShape;
    const query = try mul(&.{ p.rows, g.heads, 256, 2 });
    const key = try mul(&.{ p.capacity, g.kv, 256, 2 });
    const part = try mul(&.{ p.rows, g.heads, chunks, 4 });
    return .{ .score_stride = stride, .chunks = chunks, .sparse = sparse, .bytes = .{
        try mul(&.{ p.rows, g.projectionWidth(), 2 }),    4,                                    1024,                          1024,                                                 g.index_dim * 4,                           g.index_dim * 4,                                                          @max(@as(usize, 4), g.rotary * 2),
        query,                                            key,                                  key,                           try mul(&.{ p.rows, g.index_heads, g.index_dim, 2 }), try mul(&.{ p.capacity, g.index_dim, 2 }), @max(@as(usize, 2), try mul(&.{ p.capacity / g.ratio, g.index_dim, 2 })), if (sparse) try mul(&.{ p.rows, stride, 4 }) else 4,
        if (sparse) try mul(&.{ p.rows, idw, 4 }) else 4, if (sparse) p.rows * 4 else 4,        if (sparse) p.rows * 4 else 4, try std.math.mul(usize, part, 256),                   part,                                      part,                                                                     query,
        query,                                            try mul(&.{ p.rows, g.heads, 8, 4 }),
    } };
}
