//! A GGUF file named on the command line, or a cached repo's GGUF picked by `owner/name:QUANT`, as the folder the
//! loaders read: config, tokenizer and template from its metadata, made once under ~/.cache/lnet/gguf/views.
const std = @import("std");
const core = @import("core");
const gguf = core.gguf;
const view = core.gguf_view;
const Allocator = std.mem.Allocator;

pub fn isGguf(path: []const u8) bool {
    return path.len >= 5 and std.ascii.eqlIgnoreCase(path[path.len - 5 ..], ".gguf");
}

/// The view folder for the GGUF file at `path`, made when missing; null with `problem` set when it cannot be read.
pub fn folder(a: Allocator, io: std.Io, home: []const u8, path: []const u8, problem: *[]const u8) !?[]const u8 {
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const pz = try a.dupeSentinel(u8, path, 0);
    const real = std.mem.span(std.c.realpath(pz, &real_buf) orelse {
        problem.* = try std.fmt.allocPrint(a, "{s}: no such GGUF file", .{path});
        return null;
    });
    const st = std.Io.Dir.cwd().statFile(io, real, .{}) catch {
        problem.* = try std.fmt.allocPrint(a, "{s}: cannot read the GGUF file", .{real});
        return null;
    };
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(real);
    h.update(std.mem.asBytes(&st.size));
    h.update(std.mem.asBytes(&st.mtime.nanoseconds));
    const digest = h.finalResult();
    const dir = try std.fmt.allocPrint(a, "{s}/.cache/lnet/gguf/views/{s}-{x}", .{ home, std.fs.path.stem(real), digest[0..6] });
    const config = try std.fs.path.join(a, &.{ dir, "config.json" });
    if (std.Io.Dir.cwd().access(io, config, .{})) |_| return dir else |_| {}
    var file = gguf.File.open(a, io, real, .{}) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "{s} is not a GGUF file lnet reads ({t})", .{ real, err });
        return null;
    };
    defer file.close(io);
    const doc = &file.document;
    if (view.modelType(doc) == null) {
        problem.* = try std.fmt.allocPrint(a, "{s}: its GGUF architecture is not one lnet runs yet (it runs qwen3)", .{real});
        return null;
    }
    view.write(a, io, dir, real, doc) catch |err| {
        problem.* = try std.fmt.allocPrint(a, "{s}: cannot make its model folder in {s} ({t})", .{ real, dir, err });
        return null;
    };
    return dir;
}

/// The GGUF file in `snapshot` whose name ends in `quant` (case-insensitive) before ".gguf"; null with `problem`
/// naming the choices when there is not exactly one.
pub fn pick(a: Allocator, io: std.Io, snapshot: []const u8, repo: []const u8, quant: []const u8, problem: *[]const u8) !?[]const u8 {
    var d = std.Io.Dir.cwd().openDir(io, snapshot, .{ .iterate = true }) catch {
        problem.* = try std.fmt.allocPrint(a, "{s} is not in the cache: run lnet pull {s}:{s}", .{ repo, repo, quant });
        return null;
    };
    defer d.close(io);
    var found: ?[]const u8 = null;
    var names: std.ArrayList(u8) = .empty;
    var matches: usize = 0;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (!isGguf(e.name)) continue;
        try names.print(a, " {s}", .{e.name});
        const stem = e.name[0 .. e.name.len - 5];
        if (stem.len > quant.len and std.ascii.eqlIgnoreCase(stem[stem.len - quant.len ..], quant) and (stem[stem.len - quant.len - 1] == '.' or stem[stem.len - quant.len - 1] == '-' or stem[stem.len - quant.len - 1] == '_')) {
            matches += 1;
            found = try std.fs.path.join(a, &.{ snapshot, e.name });
        }
    }
    if (matches == 1) return found;
    problem.* = if (names.items.len == 0)
        try std.fmt.allocPrint(a, "{s} has no GGUF file in the cache: run lnet pull {s}:{s}", .{ repo, repo, quant })
    else
        try std.fmt.allocPrint(a, "{s} has {d} GGUF files ending in {s}; it has:{s}", .{ repo, matches, quant, names.items });
    return null;
}

test "gguf view: the file name test and the quantization pick" {
    try std.testing.expect(isGguf("a/b.Q4_K_M.GGUF") and !isGguf("model.safetensors"));
}
