//! topk_rows.cu's, sparse_index.cu's, sparse_rows.cu's and sparse_pool.cu's launches: top-k, scores, summaries, lists.
const std = @import("std");
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;

const narrow_name = "topk rows tf_topk_rows";
const scores_name = "sparse index tf_index_scores (64 heads)";
const r8_name = "sparse index tf_index_scores_r8 (64 heads)";
const wide_name = "topk rows tf_topk_rows_wide";
const rows_name = "sparse rows tf_index_scores_rows (64 heads)";
const pool_name = "sparse pool tf_pool_scores (64 heads)";

fn with(regs: [5]u32, static: u32, bound: u32) [5]U {
    var out: [5]U = undefined;
    for (&out, regs) |*u, r| u.* = .{ .regs = r, .static = static, .bound = bound };
    return out;
}

/// nvcc 13.0, sm_80 / 86 / 89 / 120 / 121 (--ftz=false); the scores' shared memory is 64 heads' at most.
pub const nvcc132 = [_]registry.Override{
    .{ .name = scores_name, .usage = with(.{ 40, 64, 48, 56, 56 }, 0, 64) },
    .{ .name = wide_name, .usage = with(.{ 32, 57, 57, 64, 64 }, 1288, 1024) },
};
