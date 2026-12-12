//! Gemma EXLR8 lookup and activation launches; compiler-specific resources await actual device builds.
const registry = @import("registry.zig");
const limits = @import("limits.zig");
pub const metal = [_]limits.MetalLaunch{
    .{ .name = "Gemma EXLR8 embedding gemma_embed", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "Gemma EXLR8 tf_gemma4_exlr8_lookup", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "Gemma EXLR8 tf_gemma4_ple_exlr8", .threads = 64, .tg_memory = 16, .offline = false },
    .{ .name = "Gemma EXLR8 tf_gemma4_exlr8_geglu", .threads = 256, .tg_memory = 0, .offline = false },
};
