//! A GGUF file as the folder lnet's loaders read: config.json, tokenizer.json, tokenizer_config.json,
//! generation_config.json and chat_template.jinja made from its metadata, beside a link to the file as model.gguf.
const std = @import("std");
const gguf = @import("../gguf.zig");
const views = gguf.views;
const Doc = gguf.Document;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

pub const Error = anyerror;

/// The architectures lnet's dense Llama path runs.
const architectures = [_]struct { gguf: []const u8, model_type: []const u8, class: []const u8 }{
    .{ .gguf = "qwen3", .model_type = "qwen3", .class = "Qwen3ForCausalLM" },
};

/// Each pre-tokenizer name's split pattern, as its tokenizer.json writes it.
const pre_tokenizers = [_]struct { name: []const u8, pattern: []const u8 }{
    .{ .name = "qwen2", .pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" },
    .{ .name = "llama-bpe", .pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" },
    .{ .name = "bilge", .pattern = "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+" },
};

fn int(f: *const Doc, key: []const u8) ?i128 {
    const v = f.get(key) orelse return null;
    return switch (v) {
        .uint8 => |x| x,
        .int8 => |x| x,
        .uint16 => |x| x,
        .int16 => |x| x,
        .uint32 => |x| x,
        .int32 => |x| x,
        .uint64 => |x| x,
        .int64 => |x| x,
        else => null,
    };
}

fn float(f: *const Doc, key: []const u8) ?f64 {
    const v = f.get(key) orelse return null;
    return v.float() catch @floatFromInt(int(f, key) orelse return null);
}

fn string(f: *const Doc, key: []const u8) ?[]const u8 {
    const v = f.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn array(f: *const Doc, key: []const u8) ?gguf.Array {
    const v = f.get(key) orelse return null;
    return if (v == .array) v.array else null;
}

/// The strings of a string array in order.
const Strings = struct {
    it: @typeInfo(@TypeOf(gguf.Array.iterator)).@"fn".return_type.?,

    fn of(a: gguf.Array) Strings {
        return .{ .it = a.iterator() };
    }

    fn next(s: *Strings) !?[]const u8 {
        const v = try s.it.next() orelse return null;
        return if (v == .string) v.string else error.BadGgufValue;
    }
};

fn hasTensor(f: *const Doc, name: []const u8) bool {
    return f.getTensor(name) != null;
}

const control = 3;
const user_defined = 4;

fn need(f: *const Doc, comptime fmt: []const u8, arch: []const u8) Error!i128 {
    var buf: [96]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, fmt, .{arch}) catch return error.MissingGgufKey;
    return int(f, key) orelse {
        std.log.err("gguf: no {s}", .{key});
        return error.MissingGgufKey;
    };
}

fn optional(f: *const Doc, comptime fmt: []const u8, arch: []const u8) Error!?i128 {
    var buf: [96]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, fmt, .{arch}) catch return error.MissingGgufKey;
    return int(f, key);
}

fn needFloat(f: *const Doc, comptime fmt: []const u8, arch: []const u8) Error!f64 {
    var buf: [96]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, fmt, .{arch}) catch return error.MissingGgufKey;
    return float(f, key) orelse {
        std.log.err("gguf: no {s}", .{key});
        return error.MissingGgufKey;
    };
}

/// The model_type of an architecture lnet runs, else null.
pub fn modelType(f: *const Doc) ?[]const u8 {
    const arch = string(f, "general.architecture") orelse return null;
    for (architectures) |a| if (std.mem.eql(u8, a.gguf, arch)) return a.model_type;
    return null;
}

/// config.json for the Llama path: the geometry, the GGUF marker, the end tokens.
pub fn config(w: *Writer, f: *const Doc) Error!void {
    const arch = string(f, "general.architecture") orelse return error.MissingGgufKey;
    const a = for (architectures) |x| {
        if (std.mem.eql(u8, x.gguf, arch)) break x;
    } else {
        std.log.err("gguf: architecture {s} is not one lnet runs", .{arch});
        return error.UnsupportedGgufArchitecture;
    };
    const tokens = array(f, "tokenizer.ggml.tokens") orelse return error.MissingGgufKey;
    const heads = try need(f, "{s}.attention.head_count", arch);
    const hidden = try need(f, "{s}.embedding_length", arch);
    const head_dim = try optional(f, "{s}.attention.key_length", arch) orelse @divTrunc(hidden, heads);
    var s: std.json.Stringify = .{ .writer = w, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    try field(&s, "model_type", a.model_type);
    try s.objectField("architectures");
    try s.write(&[_][]const u8{a.class});
    try field(&s, "gguf", "model.gguf");
    try field(&s, "hidden_size", hidden);
    try field(&s, "intermediate_size", try need(f, "{s}.feed_forward_length", arch));
    try field(&s, "num_hidden_layers", try need(f, "{s}.block_count", arch));
    try field(&s, "num_attention_heads", heads);
    try field(&s, "num_key_value_heads", try optional(f, "{s}.attention.head_count_kv", arch) orelse heads);
    try field(&s, "head_dim", head_dim);
    try field(&s, "vocab_size", tokens.len);
    try field(&s, "max_position_embeddings", try need(f, "{s}.context_length", arch));
    try field(&s, "rms_norm_eps", @as(f32, @floatCast(try needFloat(f, "{s}.attention.layer_norm_rms_epsilon", arch))));
    try field(&s, "rope_theta", try needFloat(f, "{s}.rope.freq_base", arch));
    try field(&s, "tie_word_embeddings", !hasTensor(f, "output.weight"));
    try field(&s, "hidden_act", "silu");
    try field(&s, "torch_dtype", "bfloat16");
    if (int(f, "tokenizer.ggml.bos_token_id")) |bos| try field(&s, "bos_token_id", bos);
    try field(&s, "eos_token_id", int(f, "tokenizer.ggml.eos_token_id") orelse return error.MissingGgufKey);
    if (std.mem.eql(u8, a.model_type, "qwen3")) {
        try field(&s, "attention_bias", false);
        try s.objectField("layer_types");
        try s.beginArray();
        for (0..@intCast(try need(f, "{s}.block_count", arch))) |_| try s.write("full_attention");
        try s.endArray();
    }
    try s.endObject();
    try w.writeByte('\n');
}

fn field(s: *std.json.Stringify, name: []const u8, v: anytype) Writer.Error!void {
    try s.objectField(name);
    try s.write(v);
}

/// tokenizer.json: GGUF's byte-level BPE vocabulary and merges, its pre-tokenizer's pattern, its control and
/// user-defined tokens as added tokens.
pub fn tokenizer(w: *Writer, f: *const Doc) Error!void {
    const model = string(f, "tokenizer.ggml.model") orelse return error.MissingGgufKey;
    if (!std.mem.eql(u8, model, "gpt2")) {
        std.log.err("gguf: tokenizer model {s} is not one lnet reads (gpt2 byte-level BPE)", .{model});
        return error.UnsupportedGgufTokenizer;
    }
    const pre = string(f, "tokenizer.ggml.pre") orelse return error.MissingGgufKey;
    const pattern = for (pre_tokenizers) |p| {
        if (std.mem.eql(u8, p.name, pre)) break p.pattern;
    } else {
        std.log.err("gguf: pre-tokenizer {s} is not one lnet knows", .{pre});
        return error.UnsupportedGgufTokenizer;
    };
    const tokens = array(f, "tokenizer.ggml.tokens") orelse return error.MissingGgufKey;
    const types = array(f, "tokenizer.ggml.token_type") orelse return error.MissingGgufKey;
    const merges = array(f, "tokenizer.ggml.merges") orelse return error.MissingGgufKey;
    if (types.len != tokens.len) return error.BadGgufValue;
    var s: std.json.Stringify = .{ .writer = w };
    try s.beginObject();
    try field(&s, "version", "1.0");
    try field(&s, "truncation", null);
    try field(&s, "padding", null);
    try s.objectField("added_tokens");
    try s.beginArray();
    var it = Strings.of(tokens);
    var ti = types.iterator();
    var id: usize = 0;
    while (try it.next()) |text| : (id += 1) {
        const tv = try ti.next() orelse return error.BadGgufValue;
        const kind: i64 = switch (tv) {
            .int32 => |x| x,
            .uint32 => |x| x,
            else => return error.BadGgufValue,
        };
        if (kind != control and kind != user_defined) continue;
        try s.beginObject();
        try field(&s, "id", id);
        try field(&s, "content", text);
        try field(&s, "single_word", false);
        try field(&s, "lstrip", false);
        try field(&s, "rstrip", false);
        try field(&s, "normalized", kind != control);
        try field(&s, "special", kind == control);
        try s.endObject();
    }
    try s.endArray();
    try field(&s, "normalizer", null);
    try s.objectField("pre_tokenizer");
    try s.beginObject();
    try field(&s, "type", "Sequence");
    try s.objectField("pretokenizers");
    try s.beginArray();
    try s.beginObject();
    try field(&s, "type", "Split");
    try s.objectField("pattern");
    try s.beginObject();
    try field(&s, "Regex", pattern);
    try s.endObject();
    try field(&s, "behavior", "Isolated");
    try field(&s, "invert", false);
    try s.endObject();
    try s.beginObject();
    try field(&s, "type", "ByteLevel");
    try field(&s, "add_prefix_space", false);
    try field(&s, "trim_offsets", false);
    try field(&s, "use_regex", false);
    try s.endObject();
    try s.endArray();
    try s.endObject();
    try field(&s, "post_processor", null);
    try s.objectField("decoder");
    try s.beginObject();
    try field(&s, "type", "ByteLevel");
    try field(&s, "add_prefix_space", true);
    try field(&s, "trim_offsets", true);
    try field(&s, "use_regex", true);
    try s.endObject();
    try s.objectField("model");
    try s.beginObject();
    try field(&s, "type", "BPE");
    try field(&s, "dropout", null);
    try field(&s, "unk_token", null);
    try field(&s, "continuing_subword_prefix", null);
    try field(&s, "end_of_word_suffix", null);
    try field(&s, "fuse_unk", false);
    try field(&s, "byte_fallback", false);
    try field(&s, "ignore_merges", false);
    try s.objectField("vocab");
    try s.beginObject();
    it = Strings.of(tokens);
    id = 0;
    while (try it.next()) |text| : (id += 1) {
        try s.objectField(text);
        try s.write(id);
    }
    try s.endObject();
    try s.objectField("merges");
    try s.beginArray();
    var mi = Strings.of(merges);
    while (try mi.next()) |m| try s.write(m);
    try s.endArray();
    try s.endObject();
    try s.endObject();
    try w.writeByte('\n');
}

fn tokenText(f: *const Doc, key: []const u8) ?[]const u8 {
    const id: usize = std.math.cast(usize, int(f, key) orelse return null) orelse return null;
    const v = (array(f, "tokenizer.ggml.tokens") orelse return null).at(id) catch return null;
    return if (v == .string) v.string else null;
}

/// tokenizer_config.json: the begin and end tokens and whether a begin token leads each prompt.
pub fn tokenizerConfig(w: *Writer, f: *const Doc) Error!void {
    var s: std.json.Stringify = .{ .writer = w, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    const add_bos = switch (f.get("tokenizer.ggml.add_bos_token") orelse gguf.Value{ .boolean = false }) {
        .boolean => |v| v,
        else => return error.BadGgufValue,
    };
    try field(&s, "add_bos_token", add_bos);
    try field(&s, "add_eos_token", false);
    if (tokenText(f, "tokenizer.ggml.bos_token_id")) |t| try field(&s, "bos_token", t);
    try field(&s, "eos_token", tokenText(f, "tokenizer.ggml.eos_token_id") orelse return error.MissingGgufKey);
    if (tokenText(f, "tokenizer.ggml.padding_token_id")) |t| try field(&s, "pad_token", t);
    try field(&s, "tokenizer_class", "PreTrainedTokenizerFast");
    try s.endObject();
    try w.writeByte('\n');
}

/// generation_config.json: the end token and the file's sampling defaults.
pub fn generationConfig(w: *Writer, f: *const Doc) Error!void {
    var s: std.json.Stringify = .{ .writer = w, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    if (int(f, "tokenizer.ggml.bos_token_id")) |bos| try field(&s, "bos_token_id", bos);
    try field(&s, "eos_token_id", int(f, "tokenizer.ggml.eos_token_id") orelse return error.MissingGgufKey);
    if (float(f, "general.sampling.temp")) |v| try field(&s, "temperature", v);
    if (float(f, "general.sampling.top_p")) |v| try field(&s, "top_p", v);
    if (int(f, "general.sampling.top_k")) |v| try field(&s, "top_k", v);
    if (float(f, "general.sampling.penalty_repeat")) |v| try field(&s, "repetition_penalty", v);
    try field(&s, "do_sample", true);
    try s.endObject();
    try w.writeByte('\n');
}

/// Writes the folder at `dir` (made if missing) for the GGUF file at the absolute `path`, parsed as `f`.
pub fn write(a: Allocator, io: std.Io, dir: []const u8, path: []const u8, f: *const Doc) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir);
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    const files = [_]struct { []const u8, *const fn (*Writer, *const Doc) Error!void }{
        .{ "config.json", config },
        .{ "tokenizer.json", tokenizer },
        .{ "tokenizer_config.json", tokenizerConfig },
        .{ "generation_config.json", generationConfig },
    };
    for (files) |entry| {
        var out: std.Io.Writer.Allocating = .init(a);
        defer out.deinit();
        try entry[1](&out.writer, f);
        try d.writeFile(io, .{ .sub_path = entry[0], .data = out.written() });
    }
    if (string(f, "tokenizer.chat_template")) |t| try d.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = t });
    d.deleteFile(io, "model.gguf") catch |err| if (err != error.FileNotFound) return err;
    try d.symLink(io, path, "model.gguf", .{});
}
