//! prefill_attention_split.cuh's launches (TF_QWEN_PROMPT_SPLITK): five-SM usage as nvcc 13.0.88 compiles them.
const reg = @import("registry.zig");
const geo = "PK13__nv_bfloat16PKhS5_PKfS7_iiiiifiPKixiii";
const maxima = "_ZN16tf_prefill_split13scores_kernelILi0ELb{d}EEEv" ++ geo ++ "iiPfS7_PjSA_";
const weights = "_ZN16tf_prefill_split13scores_kernelILi1ELb{d}EEEv" ++ geo ++ "iiPfS7_PjSA_";
const chain = "_ZN16tf_prefill_split12chain_kernelILb{d}EEEv" ++ geo ++ "iPKjS7_S7_PS1_";
const fmt = @import("std").fmt.comptimePrint;
const U = [5]@import("limits.zig").Usage;
