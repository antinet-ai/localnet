//! tf_penalize_rows' resources: nvcc 13.0.88 (the baseline), 13.2 and 13.3 compile it the same on all five targets.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
