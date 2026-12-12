//! A failed pair's bounded error label is exposed only after quarantine.
const std = @import("std");
const api = @import("engine_api");
pub fn write(w: *std.Io.Writer, status: api.Status) !void {
    const why = status.failure orelse return;
    try w.writeAll("# HELP lnet:pair_failed Quarantined pair failure by name.\n# TYPE lnet:pair_failed gauge\nlnet:pair_failed{reason=\"");
    for (why) |ch| switch (ch) {
        '\\', '"' => {
            try w.writeByte('\\');
            try w.writeByte(ch);
        },
        '\n' => try w.writeAll("\\n"),
        else => try w.writeByte(ch),
    };
    try w.writeAll("\"} 1\n");
}
