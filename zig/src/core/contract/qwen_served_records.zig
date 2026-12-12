//! The Qwen CUDA engine's MoE, plan and MTP launches, read by kernel-contract-limits from every SM's image.
const std = @import("std");
const registry = @import("registry.zig");

/// nvcc 13.0's usage, the compiler of the release fatbins.
pub const cuda_132 = [_]registry.Override{};
