const std = @import("std");
const api = @import("engine_api");
const drama_host = @import("drama_host.zig");
const Allocator = std.mem.Allocator;

pub fn openMetal(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try o.slideRefusal(a, "Macs")) |why| {
        problem.* = why;
        return null;
    }
    if (o.loops != null) {
        problem.* = "--loops: Drama 3 has no recurrent loop; serve without --loops";
        return null;
    }
    const window = o.context orelse 8192;
    if (@import("drama_budget.zig").metalShapeProblem(window, o.tp, o.rank, if (o.lanes_fixed) o.lanes else 2, o.speed_up != null)) |why| {
        problem.* = why;
        return null;
    }
    if (o.vision != null or o.precision != null or o.record != null or o.recall or o.learn != null or
        o.learn_conversations or o.slide or o.drafter != null or
        o.mtp_drafts != null or o.mtp_confidence != null or o.policy.len != 0 or
        (o.prompt_cache_gib != null and o.prompt_cache_gib.? != 0) or (o.keep != null and o.keep.? != 0) or
        (o.device != null and o.device.? != 0) or (o.segments != null and o.segments.? != 1))
    {
        problem.* = "Drama 3 Metal takes no text, vision, learning, drafting, policy or cache modifiers, and device 0 in one segment";
        return null;
    }
    if (frameProblem(@intCast(window), o.max_frames)) |why| {
        problem.* = why;
        return null;
    }
    return drama_host.open(gpa, io, o.dir, "", .{
        .context = @intCast(window),
        .lanes = if (o.lanes_fixed) o.lanes else 2,
        .silence = o.silence,
        .max_frames = o.max_frames,
        .cfg_enabled = o.cfg_enabled,
        .cfg_batched = o.cfg_batched,
    }) catch |err| {
        problem.* = if (err == error.OverMemoryLimit)
            try std.fmt.allocPrint(a, "Drama 3 needs more memory than this Mac's load limit allows (70% of RAM, or DRAMA_LOAD_LIMIT_GB); the log names the sizes", .{})
        else
            try std.fmt.allocPrint(a, "Drama 3 Metal checkpoint load failed ({s})", .{@errorName(err)});
        return null;
    };
}

fn frameProblem(context: u32, frames: ?u32) ?[]const u8 {
    _ = @import("drama_budget.zig").budget(context, frames) catch |err| return switch (err) {
        error.BadDramaMaxFrames => "Drama 3 supports --max-frames 1 through 8190",
        error.NoDramaPromptRoom => "Drama 3 --max-frames must be <= --context - 3, leaving two assembled prompt rows and one reserved row",
        error.BadDramaContext => "Drama 3 supports --context 1025 through 8192",
    };
    return null;
}
