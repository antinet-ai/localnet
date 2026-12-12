//! MOSS-Image's image decoder launches (moss_image_decoder.cu): geometry recorded; thirteen usages measured.
const std = @import("std");
const limits = @import("limits.zig");
const channels = [_]usize{ 32, 96, 192, 384 };
