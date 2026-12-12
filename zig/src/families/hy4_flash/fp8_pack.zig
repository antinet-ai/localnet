//! W8A16 CUDA weight packing for Hy4-flash: qmmf BF16/FP8G projection shares and TP=1/2/4 FP8 routed experts.
const std = @import("std");
const core = @import("core");
const weights = @import("fp8_weights.zig");
const partition = @import("fp8_partition.zig");

const Tensor = core.checkpoint.Tensor;
const Share = partition.Share;
pub const Part = struct { proj: weights.Proj, rows: Share };

fn inputs(p: weights.Proj) usize {
    return switch (p) {
        .bf16 => |t| t.dim(1),
        .fp8 => |f| f.weight.dim(1),
    };
}

fn checkProj(p: weights.Proj) !void {
    switch (p) {
        .bf16 => |t| {
            if (t.rank != 2 or t.dtype != .bf16) return error.UnexpectedTensor;
            const need = std.math.mul(usize, t.dim(0), t.dim(1)) catch return error.UnexpectedTensor;
            const bytes = std.math.mul(usize, need, 2) catch return error.UnexpectedTensor;
            if (t.bytes.len != bytes) return error.UnexpectedTensor;
        },
        .fp8 => |f| {
            const w = f.weight;
            const s = f.scale_inv;
            if (w.rank != 2 or w.dtype != .f8_e4m3 or s.rank != 2 or s.dtype != .bf16) return error.UnexpectedTensor;
            const w_bytes = std.math.mul(usize, w.dim(0), w.dim(1)) catch return error.UnexpectedTensor;
            const nb = core.quant.fp8.blocks(w.dim(0));
            const kb = core.quant.fp8.blocks(w.dim(1));
            const s_elems = std.math.mul(usize, nb, kb) catch return error.UnexpectedTensor;
            const s_bytes = std.math.mul(usize, s_elems, 2) catch return error.UnexpectedTensor;
            if (w.bytes.len != w_bytes or s.dim(0) != nb or s.dim(1) != kb or s.bytes.len != s_bytes) {
                return error.UnexpectedTensor;
            }
        },
    }
}

fn widened(gpa: std.mem.Allocator, t: Tensor) ![]f32 {
    const out = try gpa.alloc(f32, t.numel());
    errdefer gpa.free(out);
    try core.quant.fp8.widen(t, out, true);
    return out;
}

/// Pack `parts` stacked by rows and sliced to `cols` (whole 64-input groups) without requantizing.
pub const HostExperts = struct {
    up: []u32, // [E][w/32][L/32][2][32][2][4]: gate and up interleaved
    down: []u32, // [E][L/32][w/32][1][32][2][4]
    up_scale: []f32, // [E][2][w/128][L/128] (gate then up)
    down_scale: []f32, // [E][1][L/128][w/128]

    pub fn deinit(h: *HostExperts, gpa: std.mem.Allocator) void {
        gpa.free(h.up);
        gpa.free(h.down);
        gpa.free(h.up_scale);
        gpa.free(h.down_scale);
        h.* = undefined;
    }
};
