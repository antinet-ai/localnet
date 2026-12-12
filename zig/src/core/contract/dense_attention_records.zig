//! The dense OCR decoders' prompt rows: pattn_kernel at two query heads a block, head 128 and 64, every SM (nvcc 13.0).
const std = @import("std");
const registry = @import("registry.zig");
const hpc2_128 = "_ZN20tf_prefill_attention12pattn_kernelILi128ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
const hpc2_64 = "_ZN20tf_prefill_attention12pattn_kernelILi64ELi8ELi2ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifPKix";
