//! Repetition sampling launches with nvcc 13.0.88 compiled usage receipts across sm_80/86/89/120/121.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
