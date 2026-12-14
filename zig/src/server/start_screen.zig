//! The screen a bare `lnet` and `lnet help` show: the Antinet mark beside the name, this Mac and the first commands;
//! `lnet chat` opens with the same layout around its model.
const std = @import("std");
const Writer = std.Io.Writer;

pub const Colour = enum { none, ansi256, truecolor };

/// Antinet blue as an escape: truecolor, else the nearest of 256.
pub fn blue(colour: Colour) []const u8 {
    return switch (colour) {
        .none => "",
        .truecolor => "\x1b[38;2;10;124;224m",
        .ansi256 => "\x1b[38;5;32m",
    };
}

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
    const text = [_]Line{
        .{},
        .{ .text = "local net", .style = .title },
        .{ .text = "Run AI models on your Mac" },
        .{},
        .{ .text = try aboutLine(&about_buf, facts), .style = .dim },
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
    try beside(w, &text, columns, colour);
}

const chat_commands = [_]Line{
    .{ .text = "/help", .note = "every command" },
    .{ .text = "/clear", .note = "start over" },
    .{ .text = "/system <text>", .note = "set the system prompt" },
    .{ .text = "/bye", .note = "end the chat (Ctrl-D)" },
};

/// The top of an `lnet chat` conversation: the start screen's layout with the model and the chat's commands.
pub fn renderChat(w: *Writer, facts: Facts, model: []const u8, columns: usize, colour: Colour) !void {
    var about_buf: [160]u8 = undefined;
    const text = [_]Line{
        .{},
        .{ .text = "local net", .style = .title },
        .{ .text = shortName(model) },
        .{},
        .{ .text = try aboutLine(&about_buf, facts), .style = .dim },
        .{ .text = rule, .style = .dim },
        .{ .text = "Commands", .style = .title },
        .{},
        chat_commands[0],
        chat_commands[1],
        chat_commands[2],
        chat_commands[3],
        .{},
        .{ .text = "Ctrl-C", .note = "stop a reply" },
    };
    try beside(w, &text, columns, colour);
}

/// A served name without the 12-hex suffix a GGUF view adds ("Tigin-9B-Instruct-Q4_K_M-e14c2e2149b4").
pub fn shortName(name: []const u8) []const u8 {
    if (name.len < 14 or name[name.len - 13] != '-') return name;
    for (name[name.len - 12 ..]) |c| if (!std.ascii.isHex(c) or std.ascii.isUpper(c)) return name;
    return name[0 .. name.len - 13];
}

fn aboutLine(buf: []u8, facts: Facts) ![]const u8 {
    if (facts.machine) |m| return std.fmt.bufPrint(buf, "v{s} · {s}", .{ facts.version, m });
    return std.fmt.bufPrint(buf, "v{s} · run lnet device to check this Mac", .{facts.version});
}

/// `text` as a column beside the mark, or alone below min_columns.
fn beside(w: *Writer, text: []const Line, columns: usize, colour: Colour) !void {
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
            .blue => blue(colour),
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

test "chat header: the model without its view suffix beside the mark, every chat command; narrow drops the mark" {
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try renderChat(&out.writer, m4, "Tigin-9B-Instruct-Q4_K_M-e14c2e2149b4", 100, .none);
    const s = out.written();
    try t.expect(std.mem.indexOf(u8, s, "\x1b") == null);
    try t.expect(std.mem.indexOf(u8, s, mark[1] ++ "    Tigin-9B-Instruct-Q4_K_M\n") != null);
    for (chat_commands) |c| try t.expect(std.mem.indexOf(u8, s, c.text) != null and std.mem.indexOf(u8, s, c.note) != null);
    var narrow: std.Io.Writer.Allocating = .init(t.allocator);
    defer narrow.deinit();
    try renderChat(&narrow.writer, m4, "m", 50, .truecolor);
    try t.expect(std.mem.indexOf(u8, narrow.written(), mark[0]) == null);
    try t.expect(std.mem.indexOf(u8, narrow.written(), "\x1b[1mlocal net\x1b[0m") != null);
    try t.expectEqualStrings("Bilge-9B", shortName("Bilge-9B"));
    try t.expectEqualStrings("Qwen3-0.6B", shortName("Qwen3-0.6B-c43bd019da7c"));
    try t.expectEqualStrings("Model-ABCDEF123456", shortName("Model-ABCDEF123456"));
}
