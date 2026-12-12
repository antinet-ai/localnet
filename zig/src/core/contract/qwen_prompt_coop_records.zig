//! prefill_attention_coop.cuh's launches (TF_QWEN_PROMPT_COOP): five-SM usage as nvcc 13.0.88 compiles them.
const reg = @import("registry.zig");
const sym = "_ZN25tf_prefill_attention_coop11coop_kernelILi{d}ELi{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi";
const fmt = @import("std").fmt.comptimePrint;
const U = [5]@import("limits.zig").Usage;
