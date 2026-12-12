//! Missing 13.0 resources still refuse qualification after measured rows are restored.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
const none = registry.none;
const dsv41_pending = registry.dsv41_pending;
const targetDecision = registry.targetDecision;
const TargetDecision = registry.TargetDecision;
test {
    _ = @import("flashnext_heads_records.zig"); // its own test: the TP=2 DeltaNet twins' records
    _ = @import("moetile_records.zig"); // its own test: the shared down's slot-output entries
    _ = @import("qmmf_bf16_tails_records.zig"); // its own test: BF16 narrow/prompt tails and reduce_cols
    _ = @import("qmmf_prompt_records.zig"); // its own test: the 128-row BF16 prompt entries
    _ = @import("qmmf_sk1_pending.zig"); // its own test: the four physical SK1 nvcc 13.0 receipts
}
