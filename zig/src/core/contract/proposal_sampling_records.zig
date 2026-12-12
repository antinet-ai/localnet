//! Pitched-draw resources measured at stack 181 with nvcc 13.0.88 for the five SM targets.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

// The GB10 kernel-contract-limits run measured the shared buffer; nvcc 13.3 has a separate receipt.
