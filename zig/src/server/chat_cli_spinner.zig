//! One live line while `lnet chat` waits: a spinner, what it waits for and the seconds so far, erased before the
//! next real output. A thread draws it under a lock the writer of that output also takes.
const std = @import("std");

const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
const erase = "\r\x1b[K";
/// About ten frames a second.
const frame_ns = 90 * std.time.ns_per_ms;

pub const Spinner = struct {
    io: std.Io,
    out: *std.Io.Writer,
    /// "Working", "Loading Tigin-9B-Instruct-Q4_K_M".
    label: []const u8,
    /// The escape that paints the spinner: Antinet blue.
    paint: []const u8,
    lock: std.Io.Mutex = .init,
    active: bool = false, // drawn only between start and stop: an unstarted spinner writes nothing
    thread: ?std.Thread = null,
    started: u64 = 0,

    /// The line drawn from now on; a spinner whose thread cannot start draws nothing.
    pub fn start(s: *Spinner) void {
        s.started = nowNs();
        s.active = true;
        s.thread = std.Thread.spawn(.{}, loop, .{s}) catch null;
        if (s.thread == null) s.active = false;
    }

    /// The line erased and drawn no more; safe to call twice, and from the writer that comes next.
    pub fn stop(s: *Spinner) void {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        if (!s.active) return;
        s.active = false;
        s.out.writeAll(erase ++ "\x1b[?25h") catch {};
        s.out.flush() catch {};
    }

    /// Stopped, and its thread gone.
    pub fn finish(s: *Spinner) void {
        s.stop();
        if (s.thread) |t| t.join();
        s.thread = null;
    }

    fn loop(s: *Spinner) void {
        var frame: usize = 0;
        while (true) : (frame += 1) {
            {
                s.lock.lockUncancelable(s.io);
                defer s.lock.unlock(s.io);
                if (!s.active) return;
                s.draw(frame) catch {};
            }
            var ts: std.c.timespec = .{ .sec = 0, .nsec = frame_ns };
            _ = std.c.nanosleep(&ts, null);
        }
    }

    fn draw(s: *Spinner, frame: usize) !void {
        const seconds = (nowNs() - s.started) / std.time.ns_per_s;
        try s.out.writeAll(erase ++ "\x1b[?25l");
        try s.out.print("{s}{s}\x1b[0m \x1b[1m{s}\x1b[0m \x1b[2m({d}s · Ctrl-C to stop)\x1b[0m", .{ s.paint, frames[frame % frames.len], s.label, seconds });
        try s.out.flush();
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "spinner: draws while active, erases itself on stop and leaves nothing after" {
    var buf: [4096]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buf);
    var threaded: std.Io.Threaded = .init_single_threaded;
    var s: Spinner = .{ .io = threaded.io(), .out = &out, .label = "Working", .paint = "" };
    s.start();
    var ts: std.c.timespec = .{ .sec = 0, .nsec = 250 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&ts, null);
    s.finish();
    const got = out.buffered();
    try std.testing.expect(std.mem.indexOf(u8, got, "Working") != null);
    try std.testing.expect(std.mem.endsWith(u8, got, erase ++ "\x1b[?25h"));
    const len = out.buffered().len;
    s.finish();
    try std.testing.expectEqual(len, out.buffered().len);
    var idle: Spinner = .{ .io = threaded.io(), .out = &out, .label = "Working", .paint = "" };
    idle.finish();
    try std.testing.expectEqual(len, out.buffered().len);
}
