//! Actual rotary entry points against the frozen main formulas, without a model or GPU.
const std = @import("std");
const cfg = @import("src/families/gemma4/config.zig");
const cuda_cfg = cfg.For(.cuda);
const freq = @import("rope_freq");

fn wordsEqual(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}

// Frozen from main's text config; deliberately independent of selected() and its legacy enum.
fn mainText(global: bool, out: []f32) void {
    const dim: f64 = if (global) cfg.global_dim else cfg.sliding_dim;
    const theta = if (global) cfg.global_theta else cfg.sliding_theta;
    for (out, 0..) |*f, i| {
        const rotated = !global or i < cfg.global_rotated;
        f.* = if (rotated) @floatCast(1.0 / std.math.pow(f64, theta, 2.0 * @as(f64, @floatFromInt(i)) / dim)) else 0.0;
    }
}

test "Gemma RoPE: Metal and CUDA text tables preserve frozen main or select canonical explicitly" {
    const canonical = @import("rope_gate").negative or @import("sys").environment.canonicalRope();
    for ([_]bool{ false, true }) |global| {
        var got: [256]f32 = undefined;
        var cuda_got: [256]f32 = undefined;
        var want: [256]f32 = undefined;
        cfg.inverseFrequencies(global, &got);
        cuda_cfg.inverseFrequencies(global, &cuda_got);
        if (canonical) freq.proportional(if (global) cfg.global_theta else cfg.sliding_theta, if (global) cfg.global_dim else cfg.sliding_dim, if (global) cfg.global_rotated else want.len, &want) else mainText(global, &want);
        try wordsEqual(&want, &got);
        try wordsEqual(&want, &cuda_got);
    }
}
