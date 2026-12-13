//! GGUF version 3 over bytes already in memory: metadata, tensor descriptors and where the tensor data starts.
//! Every count, length, dimension and offset is checked against the bytes; nothing is copied.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const magic = 0x46554747; // "GGUF" read little-endian
pub const version = 3;
const max_dims = 4;

/// The tensor types lnet reads; any other is refused by name when a tensor needs it.
pub const Type = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q8_0 = 8,
    q4_k = 12,
    q6_k = 14,
    bf16 = 30,
    _,

    /// Weights per block and bytes per block.
    pub fn block(t: Type) ?struct { weights: usize, bytes: usize } {
        return switch (t) {
            .f32 => .{ .weights = 1, .bytes = 4 },
            .f16, .bf16 => .{ .weights = 1, .bytes = 2 },
            .q4_0 => .{ .weights = 32, .bytes = 18 },
            .q8_0 => .{ .weights = 32, .bytes = 34 },
            .q4_k => .{ .weights = 256, .bytes = 144 },
            .q6_k => .{ .weights = 256, .bytes = 210 },
            _ => null,
        };
    }
};

pub const ValueType = enum(u32) { u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, bool = 7, string = 8, array = 9, u64 = 10, i64 = 11, f64 = 12, _ };

/// A metadata value; arrays stay in the file and are walked with `Array.iterator`.
pub const Value = union(enum) {
    int: i128,
    float: f64,
    boolean: bool,
    string: []const u8,
    array: Array,
};

pub const Array = struct {
    of: ValueType,
    len: usize,
    /// The first item's bytes and the bytes left after it, inside the file.
    bytes: []const u8,

    pub fn strings(a: Array) StringIterator {
        return .{ .rest = a.bytes, .left = if (a.of == .string) a.len else 0 };
    }

    /// Item `i` as an integer, for arrays of fixed-width integers.
    pub fn int(a: Array, i: usize) ?i128 {
        const w = width(a.of) orelse return null;
        if (i >= a.len or a.of == .f32 or a.of == .f64 or a.of == .bool) return null;
        var c: Cursor = .{ .bytes = a.bytes, .at = i * w };
        return switch (a.of) {
            .u8 => c.int(u8),
            .i8 => c.int(i8),
            .u16 => c.int(u16),
            .i16 => c.int(i16),
            .u32 => c.int(u32),
            .i32 => c.int(i32),
            .u64 => c.int(u64),
            .i64 => c.int(i64),
            else => null,
        } catch null;
    }
};

pub const StringIterator = struct {
    rest: []const u8,
    left: usize,

    pub fn next(it: *StringIterator) ?[]const u8 {
        if (it.left == 0) return null;
        var c: Cursor = .{ .bytes = it.rest };
        const s = c.string() catch return null;
        it.rest = it.rest[c.at..];
        it.left -= 1;
        return s;
    }
};

pub const Tensor = struct {
    name: []const u8,
    type: Type,
    /// GGUF's order: dims[0] is the contiguous one (a matrix's k), dims[1] its rows (n).
    dims: [max_dims]u64,
    rank: usize,
    /// From the start of the tensor data.
    offset: usize,
    bytes: usize,

    pub fn rows(t: Tensor) u64 {
        var n: u64 = 1;
        for (t.dims[1..t.rank]) |d| n *= d;
        return n;
    }
};

pub const Error = error{ NotGguf, UnsupportedGgufVersion, TruncatedGguf, BadGgufValue, BadGgufTensor, DuplicateGgufKey, DuplicateGgufTensor, OutOfMemory };

pub const File = struct {
    metadata: std.StringArrayHashMapUnmanaged(Value) = .empty,
    tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty,
    alignment: usize = 32,
    /// Where the tensor data starts in the file, and how many bytes it spans.
    data_start: usize = 0,
    data_len: usize = 0,

    pub fn deinit(f: *File, a: Allocator) void {
        f.metadata.deinit(a);
        f.tensors.deinit(a);
    }

    pub fn get(f: *const File, key: []const u8) ?Value {
        return f.metadata.get(key);
    }

    pub fn int(f: *const File, key: []const u8) ?i128 {
        return switch (f.get(key) orelse return null) {
            .int => |v| v,
            else => null,
        };
    }

    pub fn float(f: *const File, key: []const u8) ?f64 {
        return switch (f.get(key) orelse return null) {
            .float => |v| v,
            .int => |v| @floatFromInt(v),
            else => null,
        };
    }

    pub fn string(f: *const File, key: []const u8) ?[]const u8 {
        return switch (f.get(key) orelse return null) {
            .string => |v| v,
            else => null,
        };
    }

    pub fn array(f: *const File, key: []const u8) ?Array {
        return switch (f.get(key) orelse return null) {
            .array => |v| v,
            else => null,
        };
    }
};

const Cursor = struct {
    bytes: []const u8,
    at: usize = 0,

    fn take(c: *Cursor, n: usize) Error![]const u8 {
        if (n > c.bytes.len - c.at) return error.TruncatedGguf;
        defer c.at += n;
        return c.bytes[c.at..][0..n];
    }

    fn int(c: *Cursor, comptime T: type) Error!T {
        return std.mem.readInt(T, (try c.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn count(c: *Cursor) Error!usize {
        return std.math.cast(usize, try c.int(u64)) orelse error.TruncatedGguf;
    }

    fn string(c: *Cursor) Error![]const u8 {
        const n = try c.count();
        return c.take(n);
    }
};

fn width(t: ValueType) ?usize {
    return switch (t) {
        .u8, .i8, .bool => 1,
        .u16, .i16 => 2,
        .u32, .i32, .f32 => 4,
        .u64, .i64, .f64 => 8,
        else => null,
    };
}

fn scalar(c: *Cursor, t: ValueType) Error!Value {
    return switch (t) {
        .u8 => .{ .int = try c.int(u8) },
        .i8 => .{ .int = try c.int(i8) },
        .u16 => .{ .int = try c.int(u16) },
        .i16 => .{ .int = try c.int(i16) },
        .u32 => .{ .int = try c.int(u32) },
        .i32 => .{ .int = try c.int(i32) },
        .u64 => .{ .int = try c.int(u64) },
        .i64 => .{ .int = try c.int(i64) },
        .f32 => .{ .float = @as(f32, @bitCast(try c.int(u32))) },
        .f64 => .{ .float = @as(f64, @bitCast(try c.int(u64))) },
        .bool => switch (try c.int(u8)) {
            0 => .{ .boolean = false },
            1 => .{ .boolean = true },
            else => error.BadGgufValue,
        },
        .string => .{ .string = try c.string() },
        else => error.BadGgufValue,
    };
}

fn value(c: *Cursor, t: ValueType) Error!Value {
    if (t != .array) return scalar(c, t);
    const of: ValueType = @fromBackingInt(@intCast(try c.int(u32)));
    const len = try c.count();
    const start = c.at;
    if (of == .string) {
        for (0..len) |_| _ = try c.string();
    } else if (width(of)) |w| {
        _ = try c.take(std.math.mul(usize, w, len) catch return error.TruncatedGguf);
    } else return error.BadGgufValue; // nested arrays: no model lnet reads has them
    return .{ .array = .{ .of = of, .len = len, .bytes = c.bytes[start..c.at] } };
}

/// Parses `bytes`, the whole file (or at least its header and tensor table) of `file_size` bytes.
pub fn parse(a: Allocator, bytes: []const u8, file_size: usize) Error!File {
    var c: Cursor = .{ .bytes = bytes };
    if (try c.int(u32) != magic) return error.NotGguf;
    if (try c.int(u32) != version) return error.UnsupportedGgufVersion;
    const n_tensors = try c.count();
    const n_kv = try c.count();
    // each entry takes at least 8 bytes: a count larger than the bytes can hold is a lie, refused before allocating
    if (n_tensors > bytes.len / 8 or n_kv > bytes.len / 8) return error.TruncatedGguf;
    var f: File = .{};
    errdefer f.deinit(a);
    try f.metadata.ensureTotalCapacity(a, n_kv);
    for (0..n_kv) |_| {
        const key = try c.string();
        const t: ValueType = @fromBackingInt(@intCast(try c.int(u32)));
        const v = try value(&c, t);
        const slot = f.metadata.getOrPutAssumeCapacity(key);
        if (slot.found_existing) return error.DuplicateGgufKey;
        slot.value_ptr.* = v;
    }
    if (f.int("general.alignment")) |al| {
        if (al <= 0 or al > 1 << 16 or !std.math.isPowerOfTwo(@as(u64, @intCast(al)))) return error.BadGgufValue;
        f.alignment = @intCast(al);
    }
    try f.tensors.ensureTotalCapacity(a, n_tensors);
    for (0..n_tensors) |_| {
        const name = try c.string();
        const rank = try c.int(u32);
        if (rank == 0 or rank > max_dims) return error.BadGgufTensor;
        var t: Tensor = .{ .name = name, .type = undefined, .dims = @splat(1), .rank = rank, .offset = 0, .bytes = 0 };
        var weights: u64 = 1;
        for (t.dims[0..rank]) |*d| {
            d.* = try c.int(u64);
            if (d.* == 0) return error.BadGgufTensor;
            weights = std.math.mul(u64, weights, d.*) catch return error.BadGgufTensor;
        }
        t.type = @fromBackingInt(@intCast(try c.int(u32)));
        t.offset = std.math.cast(usize, try c.int(u64)) orelse return error.BadGgufTensor;
        if (t.offset % f.alignment != 0) return error.BadGgufTensor;
        if (t.type.block()) |blk| {
            if (t.dims[0] % blk.weights != 0) return error.BadGgufTensor;
            const size = std.math.mul(u64, weights / blk.weights, blk.bytes) catch return error.BadGgufTensor;
            t.bytes = std.math.cast(usize, size) orelse return error.BadGgufTensor;
        }
        const slot = f.tensors.getOrPutAssumeCapacity(name);
        if (slot.found_existing) return error.DuplicateGgufTensor;
        slot.value_ptr.* = t;
    }
    f.data_start = std.mem.alignForward(usize, c.at, f.alignment);
    if (f.data_start > file_size) return error.TruncatedGguf;
    f.data_len = file_size - f.data_start;
    // a tensor of an unknown type has no known size: it is kept, refused only if a model asks for it
    for (f.tensors.values()) |t| {
        if (t.type.block() == null) continue;
        const end = std.math.add(usize, t.offset, t.bytes) catch return error.BadGgufTensor;
        if (end > f.data_len) return error.TruncatedGguf;
    }
    return f;
}

const testing = std.testing;

/// A small GGUF built in memory: two metadata keys, a string array and two tensors.
fn fixture(a: Allocator, tensor_type: u32, offset: u64) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    const str = struct {
        fn put(wr: *std.Io.Writer, s: []const u8) !void {
            try wr.writeInt(u64, s.len, .little);
            try wr.writeAll(s);
        }
    };
    try w.writeInt(u32, magic, .little);
    try w.writeInt(u32, version, .little);
    try w.writeInt(u64, 2, .little);
    try w.writeInt(u64, 3, .little);
    try str.put(w, "general.architecture");
    try w.writeInt(u32, @backingInt(ValueType.string), .little);
    try str.put(w, "qwen3");
    try str.put(w, "qwen3.block_count");
    try w.writeInt(u32, @backingInt(ValueType.u32), .little);
    try w.writeInt(u32, 36, .little);
    try str.put(w, "tokenizer.ggml.tokens");
    try w.writeInt(u32, @backingInt(ValueType.array), .little);
    try w.writeInt(u32, @backingInt(ValueType.string), .little);
    try w.writeInt(u64, 2, .little);
    try str.put(w, "a");
    try str.put(w, "bc");
    try str.put(w, "blk.0.attn_q.weight");
    try w.writeInt(u32, 2, .little);
    try w.writeInt(u64, 64, .little);
    try w.writeInt(u64, 2, .little);
    try w.writeInt(u32, tensor_type, .little);
    try w.writeInt(u64, 0, .little);
    try str.put(w, "output_norm.weight");
    try w.writeInt(u32, 1, .little);
    try w.writeInt(u64, 64, .little);
    try w.writeInt(u32, @backingInt(Type.f32), .little);
    try w.writeInt(u64, offset, .little);
    const pad = std.mem.alignForward(usize, out.written().len, 32) - out.written().len;
    try w.splatByteAll(0, pad + 64 * 4 + 160);
    return out.toOwnedSlice();
}

test "gguf: metadata, string arrays, tensor sizes by block type and the data start" {
    const bytes = try fixture(testing.allocator, @backingInt(Type.q4_0), 96);
    defer testing.allocator.free(bytes);
    var f = try parse(testing.allocator, bytes, bytes.len);
    defer f.deinit(testing.allocator);
    try testing.expectEqualStrings("qwen3", f.string("general.architecture").?);
    try testing.expectEqual(@as(i128, 36), f.int("qwen3.block_count").?);
    var it = f.array("tokenizer.ggml.tokens").?.strings();
    try testing.expectEqualStrings("a", it.next().?);
    try testing.expectEqualStrings("bc", it.next().?);
    try testing.expectEqual(@as(?[]const u8, null), it.next());
    const q = f.tensors.get("blk.0.attn_q.weight").?;
    try testing.expectEqual(Type.q4_0, q.type);
    try testing.expectEqual(@as(usize, 2 * 2 * 18), q.bytes);
    try testing.expectEqual(@as(u64, 2), q.rows());
    try testing.expectEqual(@as(usize, 0), f.data_start % 32);
    try testing.expectEqual(@as(usize, 256), f.tensors.get("output_norm.weight").?.bytes);
}

test "gguf: refuses a wrong magic, a short file, a tensor past the end and a misaligned offset" {
    const good = try fixture(testing.allocator, @backingInt(Type.q4_0), 96);
    defer testing.allocator.free(good);
    var bad = try testing.allocator.dupe(u8, good);
    defer testing.allocator.free(bad);
    bad[0] = 'X';
    try testing.expectError(error.NotGguf, parse(testing.allocator, bad, bad.len));
    for ([_]usize{ 4, 12, 40, 100 }) |cut| try testing.expectError(error.TruncatedGguf, parse(testing.allocator, good[0..cut], cut));
    const past = try fixture(testing.allocator, @backingInt(Type.q4_0), 4096);
    defer testing.allocator.free(past);
    try testing.expectError(error.TruncatedGguf, parse(testing.allocator, past, past.len));
    const skew = try fixture(testing.allocator, @backingInt(Type.q4_0), 100);
    defer testing.allocator.free(skew);
    try testing.expectError(error.BadGgufTensor, parse(testing.allocator, skew, skew.len));
    const unknown = try fixture(testing.allocator, 13, 96);
    defer testing.allocator.free(unknown);
    var f = try parse(testing.allocator, unknown, unknown.len);
    defer f.deinit(testing.allocator);
    try testing.expect(f.tensors.get("blk.0.attn_q.weight").?.type.block() == null);
}
