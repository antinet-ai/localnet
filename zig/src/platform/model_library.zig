//! The models `lnet pull`, `lnet chat` and `lnet serve` know by a short name: one GGUF file of one Hugging Face
//! repository each, checked on Apple Silicon before it was listed.
const std = @import("std");

pub const Model = struct {
    name: []const u8,
    repo: []const u8,
    /// The file is the repository's one GGUF whose name ends in this ("...-Q4_K_M.gguf").
    quant: []const u8,
    bytes: u64,
    about: []const u8,
};

pub const models = [_]Model{
    .{ .name = "tigin", .repo = "OrkhonAI/Tigin-9B-Instruct-GGUF", .quant = "Q4_K_M", .bytes = 5_531_037_856, .about = "Turkish and English chat, 9B, built on Bilge" },
    .{ .name = "t1", .repo = "mradermacher/Trendyol-LLM-8B-T1-GGUF", .quant = "Q4_K_M", .bytes = 5_027_784_032, .about = "Trendyol LLM 8B T1, Turkish chat that reasons" },
};

/// The library model called `name`, in any case.
pub fn find(name: []const u8) ?*const Model {
    for (&models) |*m| if (std.ascii.eqlIgnoreCase(m.name, name)) return m;
    return null;
}

/// `owner/repo:QUANT` for a library model.
pub fn spec(a: std.mem.Allocator, m: *const Model) ![]const u8 {
    return std.fmt.allocPrint(a, "{s}:{s}", .{ m.repo, m.quant });
}

/// Whether file `name` is the GGUF of quantization `quant`: its stem ends in it after '.', '-' or '_'.
pub fn quantMatches(name: []const u8, quant: []const u8) bool {
    if (name.len < 5 or !std.ascii.eqlIgnoreCase(name[name.len - 5 ..], ".gguf")) return false;
    const stem = name[0 .. name.len - 5];
    if (stem.len <= quant.len or !std.ascii.eqlIgnoreCase(stem[stem.len - quant.len ..], quant)) return false;
    const sep = stem[stem.len - quant.len - 1];
    return sep == '.' or sep == '-' or sep == '_';
}

test "model library: names in any case, the quantization match" {
    try std.testing.expectEqualStrings("OrkhonAI/Tigin-9B-Instruct-GGUF", find("Tigin").?.repo);
    try std.testing.expect(find("llama3") == null);
    try std.testing.expect(quantMatches("Tigin-9B-Instruct-Q4_K_M.gguf", "Q4_K_M"));
    try std.testing.expect(quantMatches("Trendyol-LLM-8B-T1.Q4_K_M.gguf", "q4_k_m"));
    try std.testing.expect(!quantMatches("Tigin-9B-Instruct-Q8_0.gguf", "Q4_K_M"));
    try std.testing.expect(!quantMatches("x-IQ4_K_M.gguf", "Q4_K_M"));
    try std.testing.expect(!quantMatches("Q4_K_M.gguf", "Q4_K_M"));
}
