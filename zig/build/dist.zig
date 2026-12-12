//! Release archives use the production native modules, not the development CLI or test programs.
const std = @import("std");
const root = @import("../../build.zig");
const grammar = @import("grammar.zig");

pub fn validVersion(v: []const u8) bool {
    var it = std.mem.splitScalar(u8, v, '.');
    var count: usize = 0;
    while (it.next()) |part| {
        if (part.len == 0 or (part.len > 1 and part[0] == '0')) return false;
        for (part) |c| if (!std.ascii.isDigit(c)) return false;
        _ = std.fmt.parseInt(u32, part, 10) catch return false;
        count += 1;
    }
    return count == 3;
}

pub const Platform = struct { label: []const u8, query: std.Target.Query };
pub const platforms = [_]Platform{
    .{ .label = "macos-arm64", .query = .{
        .cpu_arch = .aarch64,
        .os_tag = .macos,
        .cpu_model = .{ .explicit = &std.Target.aarch64.cpu.apple_m1 },
        .os_version_min = .{ .semver = .{ .major = 13, .minor = 0, .patch = 0 } },
    } },
};

/// The server binary an archive ships: Metal over the macOS SDK.
pub fn server(b: *std.Build, target: std.Build.ResolvedTarget, ids: *std.Build.Module, options: *std.Build.Step.Options, sdk: []const u8) *std.Build.Step.Compile {
    return root.distMetalServer(b, target, ids, options, sdk);
}

pub fn targets(b: *std.Build, ids: *std.Build.Module, options: *std.Build.Step.Options, version: ?[]const u8, xgrammar: ?[]const u8) void {
    const privacy = @import("release_privacy.zig").checker(b);
    const package_tests = b.addSystemCommand(&.{"python3"});
    package_tests.addFileArg(b.path("tools/release/check_package.py"));
    package_tests.addPrefixedFileArg("--path-checker=", privacy.getEmittedBin());
    package_tests.has_side_effects = true;
    b.step("test-dist-package", "CPU regression for repeated same-version archives").dependOn(&package_tests.step);
    const step = b.step("dist", "Package the macOS arm64 (M1 CPU) server");
    const smoke = b.step("dist-smoke", "Build the archive and smoke it without a checkout");
    smoke.dependOn(step);
    const sdk_override = b.option([]const u8, "dist-macos-sdk", "macOS SDK path, default xcrun macosx SDK");
    const qwen4_tokenizer = b.option([]const u8, "dist-qwen4-tokenizer", "Pinned Qwen4 Ultra release tokenizer asset directory");
    @import("release_paths_step.zig").steps(b, privacy, ids, options, sdk_override);
    if (version == null) {
        step.dependOn(&b.addFail("dist requires -Dversion=MAJOR.MINOR.PATCH; the release owner chooses the version").step);
        return;
    }
    if (xgrammar == null) {
        step.dependOn(&b.addFail("dist requires -Dxgrammar=DIR (structured output's libtfgrammar): " ++ grammar.clone).step);
        return;
    }
    const sdk = sdk_override orelse std.mem.trim(u8, b.run(&.{ "xcrun", "--sdk", "macosx", "--show-sdk-path" }), "\r\n");
    for (platforms) |p| {
        const target = b.resolveTargetQuery(p.query);
        const exe = server(b, target, ids, options, sdk);
        const pack = b.addSystemCommand(&.{"sh"});
        pack.addFileArg(b.path("tools/release/package.sh"));
        pack.addArgs(&.{ version.?, p.label });
        pack.addArtifactArg(exe);
        pack.addFileArg(b.path("LICENSE"));
        pack.addFileArg(b.path("packaging/RUNTIME.md"));
        const archives = pack.addOutputDirectoryArg("archives");
        pack.addPrefixedFileArg("--path-checker=", privacy.getEmittedBin());
        pack.addArg(b.fmt("--build-root={s}", .{@import("release_privacy.zig").absoluteRoot(b)}));
        if (qwen4_tokenizer) |dir| pack.addPrefixedDirectoryArg("--qwen4-tokenizer=", b.graph.cwdRelativePath(dir));
        if (xgrammar) |dir| pack.addPrefixedDirectoryArg("--overlay=", grammar.overlay(b, target, dir) orelse {
            step.dependOn(&b.addFail(b.fmt("-Dxgrammar={s} is not an xgrammar " ++ grammar.pinned ++ " checkout: " ++ grammar.clone, .{dir})).step);
            return;
        });
        step.dependOn(&b.addInstallDirectory(.{ .source_dir = archives, .install_dir = .prefix, .install_subdir = "dist" }).step);
        const check = b.addSystemCommand(&.{"sh"});
        check.has_side_effects = true;
        check.addFileArg(b.path("tools/release/smoke.sh"));
        check.addFileArg(archives.path(b, b.fmt("lnet-{s}-{s}.tar.gz", .{ version.?, p.label })));
        check.addArg(version.?);
        smoke.dependOn(&check.step);
    }
}

test "release versions have exactly three canonical numeric components" {
    for ([_][]const u8{ "0.0.0", "1.2.3", "123.456.789" }) |v| try std.testing.expect(validVersion(v));
    for ([_][]const u8{ "", "1.2", "1.2.3.4", "1..3", "01.2.3", "1.2.3-rc1", "1.2.3+build", "v1.2.3", "1.2.-3", "1.2.3/", "4294967296.0.0" }) |v| try std.testing.expect(!validVersion(v));
}
