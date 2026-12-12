//! Inert CUDA allocations and ordered copies; no GPU or kernel arithmetic is executed.
const std = @import("std");
const a = std.testing.allocator;
const Entry = struct { ptr: u64 = 0, len: usize = 0 };
var blocks: [512]Entry = @splat(.{});
pub var skip_copy = false;
pub var allocations: usize = 0;
pub var graphs_dropped: usize = 0;

var pinned: [8]Entry = @splat(.{});

pub fn empty() bool {
    for (blocks) |b| if (b.ptr != 0) return false;
    for (pinned) |b| if (b.ptr != 0) return false;
    return true;
}
