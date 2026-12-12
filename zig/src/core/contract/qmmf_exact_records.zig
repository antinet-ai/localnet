//! Exact NVFP4 16x128 launch geometry and 5-SM nvcc 13.0.88 resources; later compilers stay pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub fn symbol(comptime fp32: bool, comptime cluster: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi128ELi1ELi4ELi4ELb{d}ELb{d}ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @intFromBool(fp32), @intFromBool(cluster) });
}
