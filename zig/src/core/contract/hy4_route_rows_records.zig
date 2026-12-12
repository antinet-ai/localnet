//! Hy4-flash router (`hy4_route`), row helpers (`hy4_rows`), and DFly2 glue (`hy4_dfly2_glue`) 5-SM records.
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
