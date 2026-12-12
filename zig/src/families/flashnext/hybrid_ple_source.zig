//! Dense PLE keeps the maintained CUDA operation order with packed inputs and F32 convolution weight reads.
const std = @import("std");
const edit = @import("geometry_source.zig");
