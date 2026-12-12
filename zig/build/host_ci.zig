//! Host checks no per-PR job runs, in nightly shards. Fast candidates await timing on the CI runner class.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    switch (b.graph.host.result.os.tag) {
        .macos => {
            wire(b, "test-host-ci-macos-fast", "Nightly host checks without a GPU or shader compiler", &macos_fast);
            wire(b, "test-host-ci-macos-adapters", "Nightly host checks without a GPU or shader compiler", &macos_adapters);
            wire(b, "test-host-ci-macos-native", "Nightly Metal engine host checks with the Metal toolchain", &macos_native);
            wire(b, "test-host-ci-macos-deepseek", "Nightly host checks without a GPU or shader compiler", &macos_deepseek);
            wire(b, "test-host-ci-macos-lanes", "Nightly host checks without a GPU or shader compiler", &macos_lanes);
            wire(b, "test-host-ci-macos-deferred", "Nightly host checks without a GPU or shader compiler", &macos_deferred);
        },
        else => {},
    }
}

fn wire(b: *std.Build, name: []const u8, about: []const u8, names: []const []const u8) void {
    const top = b.step(name, about);
    for (names) |child| {
        const dependency = b.top_level_steps.get(child) orelse {
            top.dependOn(&b.addFail(b.fmt("{s}: host check {s} is not declared in this configuration", .{ name, child })).step);
            continue;
        };
        top.dependOn(&dependency.step);
    }
}

const macos_adapters = [_][]const u8{
    "check-glm-restore-host",
    "check-metal-prefill-rest-host",
    "check-nemotron-prefill-widths-host",
    "check-qwen35-cache-host",
    "compile-disk-identity-metal-host",
    "compile-dsv41-engram-alloc-aarch64",
    "compile-flashnext-budget-host",
    "compile-flashnext-context-entry-host",
    "compile-flashnext-legacy-host",
    "compile-fsr-metal-contract-host",
    "compile-fsr-metal-gate-host",
    "compile-gemma4-contract-host",
    "compile-gemma4-host",
    "compile-h3-host",
    "compile-h3-image-decoder-host",
    "compile-metal-residency-host",
    "compile-moss-teacher-metal",
    "compile-persistence-host",
    "compile-qwen4-metal-device",
    "compile-step5-host",
    "test-exl3",
    "test-flashnext-driver-host",
    "test-flashnext-pack-cache",
    "test-h3-modulation-bf16",
    "test-h3-read-ahead",
    "test-lfm3-metal-steps-host",
    "test-lfm2-moe-metal-steps-host",
    "test-masked-values-host",
    "test-metal-counters-host",
    "test-minimax-info-host",
    "test-minimax-m3-metal-steps-host",
    "test-minimax-q8-contract-host",
    "test-moss-image-rotary-host",
    "test-qwen-dense-geometry-host",
    "test-qwen-dense-route-host",
    "test-qwen27-draft-tree-host",
    "test-qwen27-facts-host",
    "test-qwen35-metal-steps-host",
    "test-recurrent-forks",
    "test-shared-head-cost-metal-host",
    "test-slide-metal-host",
    "test-step5-host",
    "test-token-ids-metal-host",
    "test-verbs",
};

const macos_native = [_][]const u8{"test-native"};

const macos_deepseek = [_][]const u8{
    "test-deepseek-v41-tail",
    "test-sessions-writes-host",
};

const macos_fast = [_][]const u8{
    "test-flashnext-load-admission",
    "test-flashnext-ssd-budget-host",
    "test-flashnext-ssd-review-host",
    "check-qwen27-speed-host",
    "test-qwen27-metal4-host",
    "test-cluster-membership-host",
    "test-diffusion-host",
    "test-glm-disk-charge-host",
    "test-living-metal-host",
    "test-metal-formats-host",
    "test-persistence-identity-host",
    "test-qwen27-bank-boundary-host",
    "test-qwen27-outgrown-host",
    "test-qwen27-prompt-floor-host",
    "test-qwen27-reply-cache-host",
    "test-qwen27-startup-host",
    "test-template-limits-host",
    "test-model-helpers-host",
    "test-tokenizer-host",
};

const macos_lanes = [_][]const u8{
    "test-lane-api-host",
    "test-qwen27-equality-host",
    "test-qwen27-grants-host",
    "test-qwen27-resume-host",
    "test-qwen27-shared-allocation-host",
};

const macos_deferred = [_][]const u8{
    "compile-core-blocks-contract",
    "compile-h3-image-encoder",
    "compile-h3-image-prompt",
    "compile-h3-image-vision",
    "compile-kolibri-metal",
    "compile-nemotron-metal-locate-host",
    "test-draft-metal-host",
    "test-drafter-skip-metal-host",
    "test-flint-draft-host",
    "test-gemma4-affine-host",
    "test-gemma4-metal-vtable-host",
    "test-gradient-serving",
    "test-kimi-serving-host",
    "test-metal-residency-owners-host",
    "test-mlx-tf-unit",
    "test-qwen27-metal4",
    "test-qwen27-prompt-rows-host",
    "test-qwen35-chunk-startup-metal-host",
    "test-uocr",
};
