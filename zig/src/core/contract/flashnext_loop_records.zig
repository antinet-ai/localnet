//! The looped overlay's launches (flashnext_loop.cu): nvcc 13.0's resources on the five recorded SMs.
const registry = @import("registry.zig");
const U = @import("limits.zig").Usage;

fn same(regs: [5]u32, static: u32) [5]U {
    var out: [5]U = undefined;
    for (&out, regs) |*u, r| u.* = .{ .regs = r, .static = static, .bound = 256 };
    return out;
}
