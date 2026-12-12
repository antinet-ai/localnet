//! Real Dory cancelled-prefill snapshots and restores with deterministic cache rows, not checkpoint arithmetic.
const std = @import("std");
const dory = @import("dory");
const lanes = @import("lanes");
const pc = @import("engine_api").prompt_cache;
const fake = @import("gemma4_page_driver.zig");
const a = std.testing.allocator;
const t = std.testing;
const fwd = dory.cuda_model;
const be = dory.cuda_backend;

fn keep(ctx: *anyopaque, s: *lanes.Stream, at: u32) void {
    const store: *pc.Store = @ptrCast(@alignCast(ctx));
    _ = store.keep(s.prompt(), at, s, &.{}, &.{});
}

fn cancelled(_: *anyopaque) bool {
    return true;
}

fn cancelNow(_: *anyopaque) bool {
    return false;
}

fn stream(ids: []const u32, store: *pc.Store) !lanes.Stream {
    return lanes.Stream.init(a, .{ .id = "fixture", .prompt = ids, .max_new = 16, .drafts = false, .reuse = .{ .hook = .{ .ptr = store, .at = keep, .interrupted = keep } }, .cancel_check = .{ .ptr = store, .check = cancelNow } });
}

fn prompt(scrub: bool) ![]u32 {
    const out = try a.alloc(u32, 2179);
    for (out, 0..) |*x, i| x.* = @intCast(if (scrub) i % 89 + 500 else i % 97 + 3);
    return out;
}

fn address(m: *const fwd.Model, cache: []const u64, index: usize, slot: usize, position: usize) u64 {
    const rb = m.c.kvDim() * 2;
    const row = slot * m.cacheLen(index) + position % m.cacheLen(index);
    return cache[index] + row * rb;
}

fn value(token: u32, position: usize, index: usize, v: bool) u16 {
    return @truncate(token *% 73 +% @as(u32, @truncate(position)) *% 17 +% @as(u32, @intCast(index)) *% 101 +% @as(u32, @intFromBool(v)) *% 19);
}

fn marked(s: *lanes.Stream, end: usize) void {
    if (s.reuse.hook) |hk| if (std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) hk.at(hk.ptr, s, @intCast(end));
}

fn digest(m: *const fwd.Model, slot: usize, at: usize) u64 {
    var hash = std.hash.Wyhash.init(0);
    for (0..m.sched.caches) |i| {
        const first = if (m.sched.cache_kind[i] == .full) 0 else at - @min(at, m.c.window - 1);
        for (first..at) |pos| for ([_][]u64{ m.k, m.v }) |cache| {
            const row: [*]const u8 = @ptrFromInt(address(m, cache, i, slot, pos));
            hash.update(row[0 .. m.c.kvDim() * 2]);
        };
    }
    return hash.final();
}

fn reply(hash: u64) [16]u32 {
    var prng = std.Random.DefaultPrng.init(hash);
    var out: [16]u32 = undefined;
    for (&out) |*x| x.* = prng.random().uintLessThan(u32, 131072);
    return out;
}

const Outcome = struct {
    fresh: [16]u32,
    resumed: [16]u32,
    stopped: u64,
    restored: u64,
    cached: u64,
    identity: bool,
    needed: u64,
    entries: usize,
    held: u64,
    refused: u64,
};
