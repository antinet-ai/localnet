//! Actual GLM load, transport-cap and kernel-catalog boundaries, without loading a GPU.
const std = @import("std");
const glm = @import("glm");
const registry = @import("core").contract.registry;
const t = std.testing;

test "glm packed: invalid RoCE cap text and overflow are refused" {
    for ([_][]const u8{ "", "abc", "-1", "0", "4194304", "18446744073709551615" }) |v|
        try t.expectError(error.BadRoceCap, glm.native.roceBytes(v));
    try t.expectEqual(@as(usize, 4096 << 10), try glm.native.roceBytes(null));
    try t.expectEqual(@as(usize, 1024), try glm.native.roceBytes("1"));
    try t.expectEqual(@as(usize, 4194303) * 1024, try glm.native.roceBytes("4194303"));
}
