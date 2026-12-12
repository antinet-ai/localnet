//! Ripple's CUDA attention prep: one stream's rows, or each row at its own position and stream; a warp a head.
const registry = @import("registry.zig");
