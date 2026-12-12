//! TFQ3 launch geometry: nvcc 13.0's usage on sm_80/86/89/120/121 (GB10; later compilers pending) and Metal's.
const std = @import("std");
const reg = @import("registry.zig");
const M = @import("limits.zig").MetalLaunch;
/// Flash Next's parallel dedup: 160 threads reserved in its source; M1 and M2 compile it for 160.
pub const metal = [_]M{
    .{ .name = "flashnext tfq3 fn_pw_dedup_par", .threads = 160, .tg_memory = 160 * 4 + 160, .reserved = 160, .m1 = 160, .m2 = 160 },
};
