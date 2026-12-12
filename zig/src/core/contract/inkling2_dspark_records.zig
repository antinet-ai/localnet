//! Inkling 2's DSpark drafter launches: every SM's compile records (nvcc 13.0, 13.2, 13.3).
const registry = @import("registry.zig");

/// nvcc 13.0's usage (nvcc -cubin, five SMs, the glue flags); 13.2 pending, 13.3 in measurements/pending_133.zig.
pub const cuda_132 = [_]registry.Override{};
/// nvcc 13.3's: none here, as later_pending reads 13.3 from measurements/pending_133.zig.
pub const cuda_133 = [_]registry.Override{};
