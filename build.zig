const metal_build = @import("zig/build/metal_targets.zig");
const std = @import("std");
const glm_expiry_build = @import("zig/build/glm_expiry.zig");
const builtin = @import("builtin");
const dist_build = @import("zig/build/dist.zig");
const qwen27_build = @import("zig/build/qwen27.zig");
const core_checks = @import("zig/build/core_checks.zig");
const glm_checks = @import("zig/build/glm_checks.zig");
const merge_build = @import("zig/build/merge.zig");
const flashnext_checks = @import("zig/build/flashnext_checks.zig");
const grammar_build = @import("zig/build/grammar.zig");
const counters_build = @import("zig/build/metal_counters.zig");
const exl3_build = @import("zig/build/exl3.zig");
const exlr8_build = @import("zig/build/exlr8.zig");
const server_build = @import("zig/build/server.zig");
const golden_build = @import("zig/build/golden.zig");
const contract_build = @import("zig/build/kernel_contract.zig");
const video_build = @import("zig/build/video.zig");
const sys_build = @import("zig/build/sys.zig");

comptime {
    const required = std.mem.trim(u8, @embedFile(".zig-version"), "\r\n");
    if (!std.mem.eql(u8, builtin.zig_version_string, required))
        @compileError("lnet requires Zig " ++ required);
}

const metal_lists = @import("zig/build/metal_source_lists.zig");
const kernels = metal_lists.kernels;
const generated = metal_lists.generated;
const kimi_dir = metal_lists.kimi_dir;
const kimi_kernels = metal_lists.kimi_kernels;
const nemotron_packed = metal_lists.nemotron_packed;

/// MLX's language version for mx.fast.metal_kernel on this macOS: 4.1 from 27, 4.0 on 26, 3.2 on 15, else 3.1.
const mlxMetalStd = metal_build.mlxMetalStd;

/// xcrun metal -c each source to .air with `flags`, then link them into `name`.metallib.
const metallib = metal_build.metallib;

/// The Kimi metallib: each source compiled with kimi_dir on the include path, the shared header a dependency.
const kimiMetallib = metal_build.kimiMetallib;

/// A module whose `bytes` is the metallib at `lib`, embedded at compile time.
const embedded = metal_build.embedded;

/// The page pool's own tests, and its checks under engine_api's paged store and lane host (kv_pool a module of its...
fn poolChecks(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const pool = b.createModule(.{ .root_source_file = b.path("zig/src/core/kv_pool.zig"), .target = target, .optimize = .Debug });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const checks = b.createModule(.{ .root_source_file = b.path("zig/src/core/kv_pool_checks.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "kv_pool", .module = pool }, .{ .name = "engine_api", .module = api }, .{ .name = "lanes", .module = lanes } } });
    const step = b.step("test-kv-pool", "The KV page pool: layout, leases, injected failures, the paged store and lane-host admission");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pool })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = checks })).step);
    test_step.dependOn(step);
}

pub fn build(b: *std.Build) void {
    @import("zig/build/fixed_cpu.zig").apply(b); // first: everything below compiles for the host it sets
    @import("zig/build/table_rows.zig").steps(b);
    @import("zig/build/test_allocator.zig").checks(b);
    @import("zig/build/shared_filtered_tests.zig").checks(b);
    @import("zig/build/qwen35_cache_host.zig").tests(b);
    @import("zig/build/residency_host.zig").steps(b);
    @import("zig/build/tokenizer_host.zig").steps(b);
    @import("zig/build/cluster_host.zig").steps(b);
    @import("zig/build/lane_halt_host.zig").steps(b);
    @import("zig/build/lane_status_host.zig").steps(b);
    @import("zig/build/cache_replay.zig").steps(b);
    @import("zig/build/dsv41_shared.zig").steps(b);
    @import("zig/build/dsv41_state.zig").steps(b);
    @import("zig/build/dsv41_handoff.zig").steps(b);
    @import("zig/build/dsv41_assets.zig").steps(b);
    const target = b.standardTargetOptions(.{});
    if (target.result.os.tag != .macos or target.result.cpu.arch != .aarch64)
        std.debug.panic("lnet builds only for aarch64-macos (Apple Silicon); -Dtarget asked for {s}-{s}", .{ @tagName(target.result.cpu.arch), @tagName(target.result.os.tag) });
    defer @import("zig/build/host_tests.zig").wire(b, target);
    @import("zig/build/checkpoint_io_host.zig").steps(b, target);
    @import("zig/build/artifact_identity.zig").steps(b, target);
    if (target.result.os.tag == .macos) @import("zig/build/masked_values.zig").steps(b, target, .ReleaseSafe);
    const release_version = b.option([]const u8, "version", "Release version, exactly MAJOR.MINOR.PATCH");
    if (release_version) |v| if (!dist_build.validVersion(v)) @panic("-Dversion must be exactly MAJOR.MINOR.PATCH");
    const build_options = b.addOptions();
    // Keep the existing manifest version for developer builds; releases require an explicit override.
    const manifest = @import("build.zig.zon");
    build_options.addOption([]const u8, "version", release_version orelse manifest.version);
    build_options.addOption(bool, "is_release", release_version != null);
    const slide_test_hooks = b.option(bool, "slide-test-hooks", "Living Weights test hooks, such as TF_SLIDE_FORGET_FAIL (never in a release)") orelse false;
    if (slide_test_hooks and release_version != null) @panic("-Dslide-test-hooks is for test builds: a -Dversion release never carries it");
    build_options.addOption(bool, "slide_test_hooks", slide_test_hooks);
    // One shared module: every consumer imports the same instance, so no compilation sees two roots for one file.
    const build_options_module = build_options.createModule();
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "debug, safe, fast or small (default fast)") orelse .fast;
    // Nemotron's draft vocabulary (zig/src/families/nemotron/draft_ids.txt), for every backend
    const ids_files = b.addWriteFiles();
    _ = ids_files.addCopyFile(b.path("zig/src/families/nemotron/draft_ids.txt"), "draft_ids.txt");
    const draft_ids = b.createModule(.{ .root_source_file = ids_files.add("draft_ids.zig", "pub const text = @embedFile(\"draft_ids.txt\");\n") });
    const test_step = b.step("test", "Unit tests (macOS includes available Metal device checks)");
    @import("zig/build/host_tests.zig").sharedReads(b);
    const uocr_prompt = b.createModule(.{
        .root_source_file = b.path("zig/src/families/uocr/prompt_plan.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const uocr_host = b.step("test-uocr-host", "Unlimited-OCR-2 grouped prompt plans without Metal or a GPU");
    uocr_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = uocr_prompt })).step);
    test_step.dependOn(uocr_host);
    @import("zig/build/nemotron_decode_host.zig").steps(b);
    @import("zig/build/draft_parity.zig").steps(b);
    @import("zig/build/gguf_host.zig").steps(b, test_step);
    @import("zig/build/fitq.zig").steps(b, test_step);
    @import("zig/build/glm_ocr.zig").hostTests(b, test_step);
    @import("zig/build/dots_mocr.zig").hostTests(b, test_step);
    server_build.webHostTests(b, test_step);
    server_build.ollamaHostTests(b, test_step);
    server_build.launchHostTests(b, test_step);
    @import("zig/build/qwen4.zig").steps(b, test_step);
    @import("zig/build/qwen4_ios.zig").steps(b, draft_ids);
    @import("zig/build/qwen4_loop4hc_host.zig").steps(b, test_step);
    @import("zig/build/qwen4_loop4hc_metal.zig").steps(b);
    @import("zig/build/qwen4_hc_cascade_host.zig").steps(b, test_step);
    @import("zig/build/qwen4_hc_cascade_metal.zig").steps(b);
    @import("zig/build/mlx_qwen4.zig").steps(b, optimize, test_step);
    @import("zig/build/fsr.zig").steps(b, test_step);
    @import("zig/build/checkpoint_security.zig").tests(b, test_step);
    const pipeline_registry_host = b.step("test-pipeline-registry-host", "Diffusers model_index.json admission, subcomponent trees and registry refusals on the host");
    pipeline_registry_host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/pipeline_registry.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true }) })).step);
    test_step.dependOn(pipeline_registry_host);
    @import("zig/build/quant_geometry_host.zig").steps(b, test_step);
    @import("zig/build/glm_tfq3_host.zig").steps(b, test_step);
    @import("zig/build/prefill_between_host.zig").steps(b);
    @import("zig/build/create_defaults_host.zig").steps(b, test_step);
    @import("zig/build/stage.zig").steps(b, test_step);
    @import("zig/build/glp.zig").tests(b, test_step);
    @import("zig/build/myelin_host.zig").tests(b, test_step);
    @import("zig/build/glp_steer.zig").tests(b, test_step);
    @import("zig/build/glp_serve.zig").tests(b, test_step);
    @import("zig/build/steer.zig").tests(b, test_step);
    @import("zig/build/dsv41_metal.zig").hostSteps(b);
    @import("zig/build/exl3_prompt_host.zig").add(b);
    @import("zig/build/exl3_walk_host.zig").add(b);
    _ = b.step("compile-kernels-all", "Compile all Metal runtime libraries without a GPU");
    @import("zig/build/step.zig").steps(b, test_step);
    if (b.graph.host.result.os.tag == .macos) {
        const step5_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        const empty = b.addWriteFiles().add("step5-compile-only.metallib", "");
        step5_mods.sources.addImport("nemotron_packed_metallib", embedded(b, empty, "nemotron_packed.metallib"));
        @import("zig/build/glm_tfq3_host.zig").compileSteps(b, step5_mods.metal, step5_mods.engine);
        @import("zig/build/myelin_compile.zig").compileSteps(b, step5_mods.metal, step5_mods.engine);
        @import("zig/build/step5_host.zig").steps(b, step5_mods.metal, step5_mods.engine, step5_mods.lanes);
        @import("zig/build/qwen35_cache_host.zig").compileHost(b, step5_mods.metal, step5_mods.engine, step5_mods.lanes);
    }
    @import("zig/build/h3_host.zig").tests(b, target, test_step);
    @import("zig/build/mistral_contrastive_host.zig").tests(b, test_step);
    @import("zig/build/h3_image_prompt.zig").tests(b, target, test_step);
    @import("zig/build/h3_image_decoder.zig").compileHost(b, target);
    @import("zig/build/h3_image_contract.zig").steps(b, target, optimize);
    @import("zig/build/h3_image_decoder.zig").hostSteps(b, target, optimize, test_step);
    @import("zig/build/h3_image_prompt_host.zig").steps(b, target, optimize, test_step);
    @import("zig/build/h3_image_vision.zig").steps(b, target, optimize, test_step);
    @import("zig/build/ling_host.zig").tests(b, target, test_step);
    @import("zig/build/maxwell_host.zig").tests(b, target, test_step);
    @import("zig/build/cosmos3_host.zig").tests(b, target, test_step);
    @import("zig/build/flashnext_loop_host.zig").tests(b, target, test_step);
    @import("zig/build/inkling2_host.zig").tests(b, target, test_step);
    @import("zig/build/forced_paths.zig").hosts(b, test_step, target, optimize);
    @import("zig/build/ernie5_5_host.zig").tests(b, target, test_step);
    @import("zig/build/gigachat4_host.zig").tests(b, target, test_step);
    @import("zig/build/glm_ax_host.zig").tests(b, target, test_step);
    @import("zig/build/gpt_oss_host.zig").tests(b, test_step);
    @import("zig/build/digest.zig").steps(b, test_step);
    @import("zig/build/flashnext_budget.zig").steps(b, test_step);
    @import("zig/build/flashnext_batch_host.zig").tests(b, test_step);
    @import("zig/build/lfm3_host.zig").steps(b, test_step);
    @import("zig/build/molmo3_host.zig").steps(b, test_step);
    @import("zig/build/qwen3_asr_host.zig").steps(b, test_step);
    @import("zig/build/parakeet_tdt_host.zig").steps(b, test_step);
    if (b.graph.host.result.os.tag == .macos) {
        const budget_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        const budget_empty = b.addWriteFiles().add("budget-compile-only.metallib", "");
        budget_mods.sources.addImport("nemotron_packed_metallib", embedded(b, budget_empty, "nemotron_packed.metallib"));
        @import("zig/build/metal_prompt_sources.zig").steps(b, budget_mods.metal, budget_mods.engine, test_step);
        @import("zig/build/fsr.zig").deviceSteps(b, budget_mods.metal, budget_mods.engine, budget_mods.sources);
        b.step("test-shared-head-cost-metal-host", "Metal family head-cost grants without device execution").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_mods.engine, .filters = &.{"shared head costs:"} })).step);
        b.step("test-spark25-budget-metal-host", "Spark2.5's Metal load budget: shards, stacks and scratch against the limit, no device").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_mods.engine, .filters = &.{"spark metal budget:"} })).step);
        b.step("test-token-ids-metal-host", "Drafted and fed ids past the embedding refused before any device work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = budget_mods.engine, .filters = &.{"token ids:"} })).step);
        @import("zig/build/flashnext_budget.zig").compileHost(b, budget_mods.metal, budget_mods.engine, budget_mods.lanes);
        @import("zig/build/residency_host.zig").compileHost(b, budget_mods.metal, budget_mods.engine, budget_mods.lanes);
        @import("zig/build/dsv41_metal.zig").steps(b, budget_mods.metal, budget_mods.sources, test_step);
        @import("zig/build/slide_host.zig").metal(b, budget_mods);
        @import("zig/build/moss_image_teacher_host.zig").compileMetal(b, budget_mods.metal, budget_mods.engine);
    }
    // every tracked path checks out on Windows too
    const names_run = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/tests/portable_names.zig"), .target = target }) }));
    names_run.setCwd(b.path("."));
    names_run.has_side_effects = true; // it lists the tracked trees, and a reused pass can't see a name added since
    test_step.dependOn(&names_run.step);
    @import("zig/build/moss_image_teacher_host.zig").steps(b, test_step);
    // MOSS-Image's schedule against torch's, host computations on every platform
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/families/moss_image/schedule.zig"), .target = target }) })).step);
    @import("zig/build/diffusion_host.zig").steps(b, test_step);
    @import("zig/build/metal_cost_host.zig").compile(b, draft_ids);
    const cost_cases = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/cost_rule_cases.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const cost_run = b.addRunArtifact(cost_cases);
    b.step("test-cost-rule", "CPU scripted window and interleaved head timing").dependOn(&cost_run.step);
    test_step.dependOn(&cost_run.step);
    const identity_cases = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/cost_identity.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const identity_run = b.addRunArtifact(identity_cases);
    b.step("test-cost-identity", "Streamed window-cost identity matches legacy bytes with bounded memory").dependOn(&identity_run.step);
    test_step.dependOn(&identity_run.step);
    merge_build.targets(b, target, optimize); // lnet merge's tests and tf-merge-check, host only on every OS
    const voice_tool = b.createModule(.{ .root_source_file = b.path("zig/src/server/drama_voice_tool.zig"), .target = target, .optimize = optimize });
    _ = server_build.addTo(b, voice_tool, target, optimize);
    const voice_exe = b.addExecutable(.{ .name = "drama3-voice", .root_module = voice_tool });
    b.step("drama3-voice", "Attested Drama voice files from reference WAVs, coded by drama3-generate --encode").dependOn(&b.addInstallArtifact(voice_exe, .{}).step);
    // the dashboard page is text, so its test runs on every OS and Linux CI sees it (it ran only in the macOS suite)
    const dashboard = b.createModule(.{ .root_source_file = b.path("zig/src/server/dashboard_test.zig"), .target = target, .optimize = optimize, .link_libc = true });
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dashboard })).step);
    metalTargets(b, target, optimize, draft_ids, build_options, test_step);
    @import("zig/build/gemma4_backward.zig").tests(b, test_step);
    @import("zig/build/hy4_flash.zig").tests(b, test_step);
    @import("zig/build/loader_corpus.zig").tests(b, test_step);
    const gemma4_host_sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host });
    gemma4_host_sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("gemma4-host-empty.metallib", "") });
    const gemma4_contract_host = @import("zig/build/gemma4_host.zig").tests(b, gemma4_host_sources);
    gemma4_contract_host.dependOn(@import("zig/build/glm_rows_contract.zig").host(b, gemma4_host_sources));
    if (b.graph.host.result.os.tag == .macos) {
        const gemma4_host_mods = metalEngineModules(b, b.graph.host, .Debug, draft_ids);
        gemma4_host_mods.sources.addImport("nemotron_packed_metallib", embedded(b, b.addWriteFiles().add("gemma4-compile-empty.metallib", ""), "nemotron_packed.metallib"));
        @import("zig/build/gemma4_host.zig").compileHost(b, gemma4_host_mods.metal, gemma4_host_mods.engine, gemma4_host_mods.lanes, gemma4_host_mods.sources);
        @import("zig/build/qwen27_host.zig").compileHost(b, gemma4_host_mods.metal, gemma4_host_mods.engine, gemma4_host_mods.lanes, build_options_module);
        @import("zig/build/glm_disk_host.zig").steps(b, gemma4_host_mods.metal, gemma4_host_mods.engine, gemma4_host_mods.lanes, test_step);
        @import("zig/build/prefill_widths_metal.zig").compileHost(b, gemma4_host_mods.engine, gemma4_host_mods.lanes);
        @import("zig/build/prefill_widths_metal.zig").rest(b, gemma4_host_mods.engine, gemma4_host_mods.lanes);
    }
    @import("zig/build/qwen27_host.zig").tests(b, test_step, build_options_module);
    @import("zig/build/prefill_widths_metal.zig").tests(b, test_step);
    const xgrammar = grammar_build.option(b);
    dist_build.targets(b, draft_ids, build_options, release_version, xgrammar);
    @import("zig/build/release_paths_step.zig").tests(b, test_step);
    @import("zig/build/sessions.zig").add(b, test_step);
    @import("zig/build/device.zig").steps(b, test_step);
    @import("zig/build/sessions_writes.zig").steps(b);
    @import("zig/build/gradient_host.zig").add(b);
    @import("zig/build/living_tools_host.zig").steps(b);
    @import("zig/build/flashnext_loop_host.zig").group(b);
    @import("zig/build/no_backend_host.zig").steps(b, test_step);
    poolChecks(b, b.graph.host, test_step);
    core_checks.tuneHostTests(b, b.graph.host, test_step);
    @import("zig/build/nemotron_parse.zig").hostTests(b, test_step);
    exlr8_build.hostTests(b, target, test_step);
    @import("zig/build/exl3_quant.zig").hostTargets(b, target, optimize, test_step);
    @import("zig/build/gemma4_exlr8.zig").hostTests(b, test_step);
    video_build.steps(b, target, test_step);
    const lanes_cpu = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const comb_tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lanes/comb.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) });
    b.step("test-comb-host", "Comb topology, target acceptance and allocation failure without a GPU").dependOn(&b.addRunArtifact(comb_tests).step);
    const disk_cpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/glm_disk_tests.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_cpu }},
    }) });
    const learn_recovery = b.step("test-learn-recovery", "CPU learned-state recovery and admission tests");
    for (@import("zig/build/shard_helper.zig").attach(b, learn_recovery, disk_cpu, 4)) |run| test_step.dependOn(&run.step);
    @import("zig/build/qwen27_required.zig").tests(b, lanes_cpu);
    glm_expiry_build.steps(b, test_step, lanes_cpu);
    const warning = b.addExecutable(.{ .name = "learned-warning-test", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/learned_warning_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "lanes", .module = lanes_cpu }},
    }) });
    const warning_run = b.addRunArtifact(warning);
    test_step.dependOn(&warning_run.step);
    b.step("test-learn-warning", "CPU production-log refusal, backoff and recovery test").dependOn(&warning_run.step);
    grammar_build.steps(b, target, xgrammar, lanes_cpu);
    grammar_build.hostTests(b, test_step, lanes_cpu);
    contract_build.hostTests(b, gemma4_contract_host);
    @import("zig/build/startup_states_timing.zig").step(b);
    // the CPU-only fake server and engine-less CLI (zig build server-cpu), behind zig/tests/server/build.sh
    @import("zig/build/server.zig").cpuArtefacts(b, b.graph.host, optimize, build_options);
    @import("zig/build/mcdma_pair.zig").add(b, target);
    @import("zig/build/cache_index_timing.zig").step(b);
    @import("zig/build/host_draw_timing.zig").step(b);
    @import("zig/build/gpu_draw_host.zig").step(b);
    // the chat template's nesting, step, stack and memory limits (zig/src/core/template/limits_test.zig), on every host
    const template_limits = b.createModule(.{ .root_source_file = b.path("zig/src/core/template/template.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    b.step("test-template-limits-host", "Chat template nesting, render steps, stack and memory limits without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = template_limits, .filters = &.{"security:"} })).step);
    @import("zig/build/template_prefix.zig").add(b, test_step);
    @import("zig/build/cpu.zig").steps(b, target, optimize, build_options, true, test_step);
    sys_build.wire(b);
    @import("zig/build/checkpoint_config.zig").tests(b);
    @import("zig/build/checkpoint_config.zig").wire(b);
    @import("zig/build/save_guard.zig").wire(b);
    @import("zig/build/cpu_contract.zig").steps(b, test_step);
    @import("zig/build/bf16_round.zig").wire(b, test_step);
    @import("zig/build/tfq3_format.zig").wire(b, test_step);
    @import("zig/build/chunked_write.zig").wire(b, test_step);
    @import("zig/build/qwen35_layers.zig").wire(b, test_step);
    @import("zig/build/dev_tools.zig").wire(b, target);
    @import("zig/build/profile.zig").wire(b, test_step);
    @import("zig/build/model_helpers_host.zig").steps(b);
    @import("zig/build/host_ci.zig").steps(b);
    @import("zig/build/shared_filtered_tests.zig").wire(b);
    @import("zig/build/test_reads.zig").wire(b); // tests declare the files they read
    @import("zig/build/test_allocator.zig").wire(b);
    @import("zig/build/env_graph.zig").write(b); // last: every step and import is wired
}

/// The native Metal server build is owned by its own module.
const nativeServer = @import("zig/build/metal_server.zig").nativeServer;

/// macOS: the metallib, the Metal runtime's test programs and the engine over Metal.
const metalTargets = metal_build.metalTargets;

/// The server and distribution use the same embedded-source Metal engine.
const metalEngineModules = metal_build.metalEngineModules;

pub const distMetalServer = metal_build.distMetalServer;

test {
    _ = dist_build;
}
