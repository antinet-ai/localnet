//! Hy4-flash paged MLA (`hy4_mla_paged`, `hy4_mla_attn_paged`, `hy4_mla_c2`) 5-SM launch records (`nvcc 13.0`).
const std = @import("std");
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;

fn sameS(b: u32, s: u32, r80: u32, r86: u32, r89: u32, r120: u32, r121: u32) [5]U {
    return .{
        .{ .regs = r80, .static = s, .bound = b },
        .{ .regs = r86, .static = s, .bound = b },
        .{ .regs = r89, .static = s, .bound = b },
        .{ .regs = r120, .static = s, .bound = b },
        .{ .regs = r121, .static = s, .bound = b },
    };
}
