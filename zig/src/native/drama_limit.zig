//! A device plus pinned cap held for the opened speech engine's entire lifetime.
const std = @import("std");

fn fits(room: u64, more: usize, lane_bytes: u64, guide_bytes: u64) bool {
    const need = std.math.mul(u64, more, std.math.add(u64, lane_bytes, guide_bytes) catch return false) catch return false;
    return need <= room;
}

test "drama admission: each further lane counts its guidance state with its own" {
    try std.testing.expect(fits(30, 3, 10, 0));
    try std.testing.expect(!fits(30, 3, 10, 1)); // the plain plan fits, the guided one does not
    try std.testing.expect(fits(33, 3, 10, 1));
    try std.testing.expect(fits(0, 0, 10, 1));
    try std.testing.expect(!fits(std.math.maxInt(u64), 2, std.math.maxInt(u64), 1));
}
