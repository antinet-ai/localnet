//! DeepSeek V4.1's release-format CUDA launches (release_proj.cu, release_glue.cu): sm_121a images only.
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;
const off: U = .{ .regs = 0, .static = 0, .bound = 0 };

fn on121(regs: u32, static: u32, bound: u32) [5]U {
    return .{ off, off, off, off, .{ .regs = regs, .static = static, .bound = bound } };
}

fn launch(comptime image: []const u8, comptime symbol: []const u8, threads: u32, dynamic: u32) @import("limits.zig").CudaLaunch {
    return .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = dynamic, .opt_in = dynamic > 48 * 1024, .min_sm = 121 };
}

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda_135 = [_]registry.Override{
    .{ .name = "dsv41_rel tf_dsv41_rel_fp8", .usage = on121(71, 0, 64) },
    .{ .name = "dsv41_rel tf_dsv41_rel_fp8_mid", .usage = on121(118, 0, 128) },
    .{ .name = "dsv41_rel tf_dsv41_rel_bf16", .usage = on121(64, 0, 64) },
    .{ .name = "dsv41_rel tf_dsv41_rel_bf16_mid", .usage = on121(72, 0, 128) },
    .{ .name = "dsv41_rel tf_dsv41_rel_bf16_prompt", .usage = on121(127, 0, 512) },
    .{ .name = "dsv41_rel tf_dsv41_rel_fp8_warp", .usage = on121(76, 0, 128) },
    .{ .name = "dsv41_rel tf_dsv41_rel_bf16_warp", .usage = on121(64, 0, 128) },
    .{ .name = "dsv41_rel_ex tf_dsv41_rel_gateup", .usage = on121(104, 0, 32) },
    .{ .name = "dsv41_rel_ex tf_dsv41_rel_gateup_prompt", .usage = on121(152, 0, 128) },
    .{ .name = "dsv41_rel_ex tf_dsv41_rel_down", .usage = on121(77, 0, 32) },
    .{ .name = "dsv41_rel_glue tf_dsv41_rel_actq", .usage = on121(26, 0, 256) },
    .{ .name = "dsv41_rel_glue tf_dsv41_rel_rms_actq", .usage = on121(46, 32, 256) },
};
