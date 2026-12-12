//! Reads the kernels list of a zebin's .ze_info YAML: each kernel's work-group, SLM, sub-group and GRF mode.
const std = @import("std");
const zebin = @import("zebin.zig");

pub const Error = error{ BadZeInfo, OutOfMemory };

fn field(line: []const u8, key: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, line, " ");
    if (!std.mem.startsWith(u8, t, key)) return null;
    if (t.len <= key.len or t[key.len] != ':') return null;
    return std.mem.trim(u8, t[key.len + 1 ..], " ");
}

fn number(text: []const u8) Error!u32 {
    return std.fmt.parseInt(u32, std.mem.trim(u8, text, " "), 10) catch error.BadZeInfo;
}

fn triple(text: []const u8) Error![3]u32 {
    const inner = std.mem.trim(u8, std.mem.trim(u8, text, " "), "[]");
    var it = std.mem.splitScalar(u8, inner, ',');
    var out: [3]u32 = undefined;
    for (&out) |*v| {
        const part = it.next() orelse return error.BadZeInfo;
        v.* = try number(part);
    }
    return out;
}
