//! Valid-value rows for LNET_PREFILL_BETWEEN, kept outside environment_valid_cases.zig.
pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "LNET_PREFILL_BETWEEN", .raw = "0", .n = 0 },
        .{ .name = "LNET_PREFILL_BETWEEN", .raw = " 256\t", .n = 256 },
        .{ .name = "LNET_PREFILL_BETWEEN", .raw = "4294967295", .n = 4294967295 },
    };
}
