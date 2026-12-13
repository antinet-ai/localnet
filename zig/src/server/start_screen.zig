//! The screen a bare `lnet` and `lnet help` show: the Antinet mark beside the name, this Mac and the first commands.
const std = @import("std");
const Writer = std.Io.Writer;

pub const Colour = enum { none, ansi256, truecolor };

pub const Facts = struct {
    version: []const u8,
    /// "Apple M4 · 16 GB"; null when the machine could not be read.
    machine: ?[]const u8,
};

/// Below this many columns the mark is left out.
pub const min_columns = 64;

const mark_columns = 22;
const mark = [_][]const u8{
    "     ⣀⣤⣶⣾⣿⣿⣿⣿⣷⣶⣤⣀     ",
    "  ⢀⣴⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⣦⡀  ",
    " ⢠⣾⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⡄ ",
    "⢠⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠿⠿⠿⠿⠿⠿⣿⣿⣿⡄",
    "⠈⠉⠉⠁       ⢀⣀⣀⣀⣀  ⣿⠿⠿⠷",
    "⣶⣶⣶⣾⠋⠉⠉⠉⠉⠉⠁       ⢀⣀⣀⣀",
    "⢿⣿⣿⡏ ⠰⠶⠶⠶⠶⠾⠿⠿⠿⠛  ⣿⣿⣿⣿⡿",
    "⠘⣿⣿⡀ ⢀⣀⣀⣀⣀⣀⣀⣀⣠⣤⣤⣼⣿⣿⣿⣿⠃",
    " ⠘⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡿⠃ ",
    "  ⠈⠻⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡿⠟⠁  ",
    "     ⠉⠛⠿⢿⣿⣿⣿⣿⡿⠿⠛⠉     ",
};
/// The mark starts on this line of the text column, so the two sit centred on each other.
const mark_top = 1;

const Style = enum { plain, title, dim, blue };
const Line = struct { text: []const u8 = "", style: Style = .plain, note: []const u8 = "" };

const commands = [_]Line{
    .{ .text = "lnet models", .note = "what this Mac can run" },
    .{ .text = "lnet pull <model>", .note = "download a model" },
    .{ .text = "lnet chat <model>", .note = "chat in the terminal" },
    .{ .text = "lnet serve <model>", .note = "OpenAI-compatible API" },
};
const help = Line{ .text = "lnet help", .note = "every command" };
const command_width = 20;
const rule = "────────────────────────────────────";

pub fn render(w: *Writer, facts: Facts, columns: usize, colour: Colour) !void {
    var about_buf: [160]u8 = undefined;
    const about = if (facts.machine) |m|
        try std.fmt.bufPrint(&about_buf, "v{s} · {s}", .{ facts.version, m })
    else
        try std.fmt.bufPrint(&about_buf, "v{s} · run lnet device to check this Mac", .{facts.version});
    const text = [_]Line{
        .{},
        .{ .text = "local net", .style = .title },
        .{ .text = "Run AI models on your Mac" },
        .{},
        .{ .text = about, .style = .dim },
        .{ .text = rule, .style = .dim },
        .{ .text = "Get started", .style = .title },
        .{},
        commands[0],
        commands[1],
        commands[2],
        commands[3],
        .{},
        help,
    };
    const with_mark = columns >= min_columns;
    try w.writeAll("\n");
    for (text, 0..) |line, i| {
        try w.writeAll("  ");
        if (with_mark) {
            const row = if (i >= mark_top and i - mark_top < mark.len) mark[i - mark_top] else "";
            if (row.len > 0) {
                try paint(w, colour, .blue, row);
            } else if (line.text.len > 0) try w.splatByteAll(' ', mark_columns);
            if (line.text.len > 0) try w.writeAll("    ");
        }
        try writeLine(w, colour, line);
        try w.writeAll("\n");
    }
    try w.writeAll("\n");
}

fn writeLine(w: *Writer, colour: Colour, line: Line) !void {
    if (line.note.len == 0) return if (line.text.len > 0) paint(w, colour, line.style, line.text) else {};
    try w.writeAll("  ");
    try paint(w, colour, .plain, line.text);
    try w.splatByteAll(' ', command_width - line.text.len);
    try paint(w, colour, .dim, line.note);
}

fn paint(w: *Writer, colour: Colour, style: Style, text: []const u8) !void {
    const start = switch (colour) {
        .none => "",
        .ansi256, .truecolor => switch (style) {
            .plain => "",
            .title => "\x1b[1m",
            .dim => "\x1b[2m",
            .blue => if (colour == .truecolor) "\x1b[38;2;10;124;224m" else "\x1b[38;5;32m",
        },
    };
    try w.writeAll(start);
    try w.writeAll(text);
    if (start.len > 0) try w.writeAll("\x1b[0m");
}

/// The colour a terminal on this stdout takes: none for a pipe, `NO_COLOR` or `TERM=dumb`.
pub fn colourFor(tty: bool, env: *const std.process.Environ.Map) Colour {
    if (!tty) return .none;
    if (env.get("NO_COLOR")) |v| if (v.len > 0) return .none;
    if (env.get("TERM")) |v| if (std.mem.eql(u8, v, "dumb")) return .none;
    const depth = env.get("COLORTERM") orelse return .ansi256;
    return if (std.mem.eql(u8, depth, "truecolor") or std.mem.eql(u8, depth, "24bit")) .truecolor else .ansi256;
}

/// The terminal's width from stdout, else null for a pipe or an unknown size.
pub fn columnsOf() ?usize {
    var ws: std.c.winsize = .{ .row = 0, .col = 0, .xpixel = 0, .ypixel = 0 };
    if (std.c.ioctl(1, std.c.T.IOCGWINSZ, &ws) != 0 or ws.col == 0) return null;
    return ws.col;
}

const t = std.testing;

fn shown(facts: Facts, columns: usize, colour: Colour) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    errdefer out.deinit();
    try render(&out.writer, facts, columns, colour);
    return out.toOwnedSlice();
}

const m4: Facts = .{ .version = "1.0.0", .machine = "Apple M4 · 16 GB" };

test "start screen: plain at full width puts the mark beside the name, the machine and every first command" {
    const s = try shown(m4, 100, .none);
    defer t.allocator.free(s);
    try t.expect(std.mem.indexOf(u8, s, "\x1b") == null);
    var lines = std.mem.splitScalar(u8, s, '\n');
    _ = lines.next();
    _ = lines.next();
    const title = lines.next().?;
    try t.expect(std.mem.startsWith(u8, title, "  " ++ mark[0] ++ "    local net"));
    try t.expect(std.mem.indexOf(u8, s, "v1.0.0 · Apple M4 · 16 GB") != null);
    for (commands ++ [_]Line{help}) |c| try t.expect(std.mem.indexOf(u8, s, c.text) != null and std.mem.indexOf(u8, s, c.note) != null);
    for (mark) |row| try t.expectEqual(@as(usize, mark_columns), try std.unicode.utf8CountCodepoints(row));
}

test "start screen: narrow drops the mark and keeps every word" {
    const s = try shown(m4, 50, .none);
    defer t.allocator.free(s);
    try t.expect(std.mem.indexOf(u8, s, mark[0]) == null);
    try t.expect(std.mem.indexOf(u8, s, "\n  local net\n") != null);
    try t.expect(std.mem.indexOf(u8, s, "    lnet serve <model>  OpenAI-compatible API\n") != null);
}

test "start screen: colour paints the mark blue and the name bold; an unread machine says how to check it" {
    const s = try shown(.{ .version = "1.0.0", .machine = null }, 100, .truecolor);
    defer t.allocator.free(s);
    try t.expect(std.mem.indexOf(u8, s, "\x1b[38;2;10;124;224m" ++ mark[0] ++ "\x1b[0m") != null);
    try t.expect(std.mem.indexOf(u8, s, "\x1b[1mlocal net\x1b[0m") != null);
    try t.expect(std.mem.indexOf(u8, s, "v1.0.0 · run lnet device to check this Mac") != null);
    const c = try shown(m4, 100, .ansi256);
    defer t.allocator.free(c);
    try t.expect(std.mem.indexOf(u8, c, "\x1b[38;5;32m") != null);
}

test "start screen: no colour for a pipe, NO_COLOR or a dumb terminal" {
    var env: std.process.Environ.Map = .init(t.allocator);
    defer env.deinit();
    try t.expectEqual(Colour.none, colourFor(false, &env));
    try t.expectEqual(Colour.ansi256, colourFor(true, &env));
    try env.put("COLORTERM", "truecolor");
    try t.expectEqual(Colour.truecolor, colourFor(true, &env));
    try env.put("TERM", "dumb");
    try t.expectEqual(Colour.none, colourFor(true, &env));
    try env.put("TERM", "xterm-256color");
    try env.put("NO_COLOR", "1");
    try t.expectEqual(Colour.none, colourFor(true, &env));
}
