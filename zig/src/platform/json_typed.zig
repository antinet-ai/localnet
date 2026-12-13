//! Typed reads through std.json.Value. std.json's own typed parse reads an integer like 1e3 through a 128-bit float,
//! which links compiler-rt's memcpy over libSystem's; here integers come from their decimal text.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Unknown = enum { ignore, refuse };
pub const Error = std.json.ParseFromValueError || error{UnknownField};

/// `T` from JSON text; strings and slices are allocated in `a`, so pass an arena.
pub fn parse(comptime T: type, a: Allocator, bytes: []const u8, comptime unknown: Unknown) !T {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .parse_numbers = false });
    return read(T, a, root, unknown);
}

pub fn read(comptime T: type, a: Allocator, source: std.json.Value, comptime unknown: Unknown) Error!T {
    switch (@typeInfo(T)) {
        .int => switch (source) {
            .number_string => |raw| return decimalInteger(T, raw),
            else => return error.UnexpectedToken,
        },
        .optional => |info| {
            if (source == .null) return null;
            return try read(info.child, a, source, unknown);
        },
        .@"struct" => |info| {
            if (source != .object) return error.UnexpectedToken;
            if (unknown == .refuse) {
                var keys = source.object.iterator();
                while (keys.next()) |e| {
                    const known = inline for (info.field_names) |name| {
                        if (std.mem.eql(u8, e.key_ptr.*, name)) break true;
                    } else false;
                    if (!known) return error.UnknownField;
                }
            }
            var result: T = undefined;
            inline for (info.field_names, info.field_types, info.field_attrs) |name, Field, attrs| {
                @field(result, name) = if (source.object.get(name)) |v|
                    try read(Field, a, v, unknown)
                else
                    attrs.defaultValue(Field) orelse return error.MissingField;
            }
            return result;
        },
        .array => |info| {
            if (source != .array or source.array.items.len != info.len) return error.UnexpectedToken;
            var result: T = undefined;
            for (&result, source.array.items) |*out, item| out.* = try read(info.child, a, item, unknown);
            return result;
        },
        .pointer => |info| {
            if (info.size != .slice) @compileError("only slice pointers are read: " ++ @typeName(T));
            if (info.child == u8 and source == .string) return a.dupe(u8, source.string);
            if (source != .array) return error.UnexpectedToken;
            const values = try a.alloc(info.child, source.array.items.len);
            for (values, source.array.items) |*out, item| out.* = try read(info.child, a, item, unknown);
            return values;
        },
        .bool, .@"enum" => return std.json.innerParseFromValue(T, a, source, .{}),
        else => @compileError("unsupported JSON field type " ++ @typeName(T)),
    }
}

/// An integer written in decimal, with an optional fraction and exponent that leave it whole: 64, 6.4e1, 640e-1.
fn decimalInteger(comptime T: type, raw: []const u8) Error!T {
    if (std.mem.indexOfAny(u8, raw, ".eE") == null) return std.fmt.parseInt(T, raw, 10);
    const negative = raw[0] == '-';
    const unsigned = if (negative or raw[0] == '+') raw[1..] else raw;
    const split = std.mem.indexOfAny(u8, unsigned, "eE") orelse unsigned.len;
    const mantissa = unsigned[0..split];
    const exponent = if (split == unsigned.len) 0 else try std.fmt.parseInt(i64, unsigned[split + 1 ..], 10);
    const point = std.mem.indexOfScalar(u8, mantissa, '.') orelse mantissa.len;
    const decimal_places: i64 = @intCast(mantissa.len -| (point + 1));
    const significant = std.mem.trimEnd(u8, mantissa, "0");
    const zeros: i64 = @intCast(mantissa.len - significant.len);
    var seen_digit = zeros != 0;
    var value: T = 0;
    for (significant, 0..) |ch, index| {
        if (index == point) continue;
        if (ch < '0' or ch > '9') return error.InvalidNumber;
        seen_digit = true;
        value = try std.math.add(T, try std.math.mul(T, value, 10), @intCast(ch - '0'));
    }
    if (!seen_digit) return error.InvalidNumber;
    if (value == 0) return 0;
    if (negative) {
        if (comptime @typeInfo(T).int.signedness == .unsigned) return error.Overflow else value = -value;
    }
    const places = try std.math.add(i64, exponent, zeros - decimal_places);
    if (places < 0) return error.InvalidNumber;
    const power = std.math.cast(T, places) orelse return error.Overflow;
    const scale = std.math.powi(T, 10, power) catch return error.Overflow;
    return std.math.mul(T, value, scale);
}

const t = std.testing;

test "json typed: integers from their decimal text, nested structs, arrays, optionals and defaults" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const Inner = struct { cut: [2]u32 = .{ 0, 0 }, on: bool = false };
    const T = struct { n: u16, big: u64, inner: Inner, list: []const usize, name: []const u8, maybe: ?u8 = null, left: u8 = 7 };
    const v = try parse(T, arena.allocator(), "{\"n\":6.4e1,\"big\":1e18,\"inner\":{\"cut\":[1,2],\"on\":true},\"list\":[3,40e-1],\"name\":\"x\",\"maybe\":null}", .refuse);
    try t.expectEqual(@as(u16, 64), v.n);
    try t.expectEqual(@as(u64, 1_000_000_000_000_000_000), v.big);
    try t.expectEqual([2]u32{ 1, 2 }, v.inner.cut);
    try t.expect(v.inner.on);
    try t.expectEqualSlices(usize, &.{ 3, 4 }, v.list);
    try t.expectEqualStrings("x", v.name);
    try t.expectEqual(@as(?u8, null), v.maybe);
    try t.expectEqual(@as(u8, 7), v.left);
}

test "json typed: refuses fractions, overflow, wrong kinds and, when asked, unknown keys" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const T = struct { n: u8 };
    try t.expectError(error.InvalidNumber, parse(T, a, "{\"n\":1.5}", .ignore));
    try t.expectError(error.Overflow, parse(T, a, "{\"n\":256}", .ignore));
    try t.expectError(error.Overflow, parse(T, a, "{\"n\":-1}", .ignore));
    try t.expectError(error.UnexpectedToken, parse(T, a, "{\"n\":\"1\"}", .ignore));
    try t.expectError(error.MissingField, parse(T, a, "{}", .ignore));
    try t.expectError(error.UnknownField, parse(T, a, "{\"n\":1,\"x\":2}", .refuse));
    try t.expectEqual(@as(u8, 1), (try parse(T, a, "{\"n\":1,\"x\":2}", .ignore)).n);
    try t.expectEqual(@as(i8, -20), (try parse(struct { n: i8 }, a, "{\"n\":-2e1}", .ignore)).n);
}
