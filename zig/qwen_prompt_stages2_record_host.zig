//! The measured sm121 compiled receipt must qualify without inventing lower-SM records or a launch bound.
const std = @import("std");
const registry = @import("src/core/contract/registry.zig");
const records = @import("src/core/contract/qwen_prompt_stages2_records.zig");
