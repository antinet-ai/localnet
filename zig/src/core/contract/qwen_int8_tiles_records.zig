//! w4a8_prefill.cu's smaller prompt tiles (TF_QWEN_INT8_TILES): five-SM usage as nvcc 13.0.88 compiles them.
const reg = @import("registry.zig");
const U = [5]@import("limits.zig").Usage;
