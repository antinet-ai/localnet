//! Native dense mixers keep source-derived Metal ceilings and nvcc 13.0 CUDA receipts only on sm_121.
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const suffixes = [_][]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
const production = [_]limits.MetalLaunch{
    .{ .name = "qwen4-native moe q4_route", .threads = 32, .reserved = 32, .tg_memory = 0 },
    .{ .name = "qwen4-native moe q4_mix", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native moe q4_mix_exl3", .threads = 128, .reserved = 128, .tg_memory = 0 },
    .{ .name = "qwen4-native hc qwen4_hc_sums", .threads = 256, .reserved = 256, .tg_memory = 8 * 8 * 4 },
    .{ .name = "qwen4-native hc qwen4_hc_normed", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native hc qwen4_hc_mix", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native hc qwen4_dense_act", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native gdn-silu qwen4_gdn_chain", .threads = 1024, .reserved = 1024, .tg_memory = 4 * 16 * 128 * 2 + 2 * 16 * 2 * 4 + 16 * 4 },
    .{ .name = "qwen4-native gdn-sigmoid qwen4_gdn_chain", .threads = 1024, .reserved = 1024, .tg_memory = 4 * 16 * 128 * 2 + 2 * 16 * 2 * 4 + 16 * 4 },
    .{ .name = "qwen4-native qsa qwen4_attn_prep", .threads = 256, .reserved = 256, .tg_memory = (256 / 32 + 256) * 4 },
    .{ .name = "qwen4-native qsa qwen4_idx_pool", .threads = 128, .reserved = 128, .tg_memory = (128 / 32 + 128) * 4 },
    .{ .name = "qwen4-native qsa qwen4_idx_scores", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native qsa qwen4_idx_select", .threads = 1024, .reserved = 1024, .tg_memory = 17680 },
    .{ .name = "qwen4-native qsa qwen4_attn_parts", .threads = 256, .reserved = 256, .tg_memory = (8 + 8 + 8 * 256) * 4 },
    .{ .name = "qwen4-native qsa qwen4_attn_merge", .threads = 256, .reserved = 256, .tg_memory = 0 },
    .{ .name = "qwen4-native ple qwen4_ple_gate", .threads = 256, .reserved = 256, .tg_memory = 3 * 8 * 4 },
    .{ .name = "qwen4-native ple qwen4_ple_conv", .threads = 256, .reserved = 256, .tg_memory = 0 },
};
pub const metal = blk: {
    @setEvalBranchQuota(10000);
    var out: [85]limits.MetalLaunch = undefined;
    var at = 0;
    for (production) |record| {
        for (.{ "", "bad_nan", "bad_repeat", "bad_tail", "bad_sums" }) |control| {
            if (@import("std").mem.indexOf(u8, record.name, "qwen4_idx_select") != null and @import("std").mem.eql(u8, control, "bad_sums")) continue;
            var next = record;
            if (control.len > 0) {
                const space = @import("std").mem.lastIndexOfScalar(u8, record.name, ' ').?;
                next.name = record.name[0..space] ++ " " ++ control ++ record.name[space..];
            }
            out[at] = next;
            at += 1;
        }
    }
    out[at] = .{ .name = "qwen4-native exlr8 q4_exlr8_jobs", .threads = 32, .reserved = 32, .tg_memory = 0 };
    at += 1;
    if (at != out.len) @compileError("Qwen4 Metal inventory changed");
    break :blk out;
};
