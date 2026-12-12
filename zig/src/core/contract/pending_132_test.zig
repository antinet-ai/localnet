//! Explicit compiler selection keeps newly recorded 13.0 resources separate from later receipts.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const fresh130 = @import("measurements/main_130.zig");

test {
    _ = fresh130; // its own receipts tests; registry.zig stays within 600 lines
}

fn receipt133(name: []const u8) ?[5]limits.Usage {
    for (@import("measurements/pending_133.zig").records) |r| if (std.mem.eql(u8, r.name, name)) return r.usage;
    return null;
}
