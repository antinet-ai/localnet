//! The opt-in two-stage prompt launch with its measured sm121 compiler receipt; lower SMs remain inapplicable.
const registry = @import("registry.zig");

const measured = blk: {
    var usage = registry.none;
    usage[4] = .{ .regs = 128, .static = 0, .bound = 256 };
    break :blk usage;
};
