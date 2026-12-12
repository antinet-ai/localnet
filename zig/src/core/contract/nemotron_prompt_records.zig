const Override = @import("registry.zig").Override;

pub const cuda_132 = [_]Override{
    .{ .name = "ck tf_ck4_down_f32_prompt", .usage = .{ .{ .regs = 80, .static = 36864, .bound = 256 }, .{ .regs = 90, .static = 36864, .bound = 256 }, .{ .regs = 90, .static = 36864, .bound = 256 }, .{ .regs = 126, .static = 36864, .bound = 256 }, .{ .regs = 126, .static = 36864, .bound = 256 } } },
    .{ .name = "ck tf_ck4_down_sum_prompt", .usage = .{ .{ .regs = 164, .static = 36864, .bound = 256 }, .{ .regs = 164, .static = 36864, .bound = 256 }, .{ .regs = 164, .static = 36864, .bound = 256 }, .{ .regs = 224, .static = 36864, .bound = 256 }, .{ .regs = 224, .static = 36864, .bound = 256 } } },
};
