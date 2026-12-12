//! LFM2's attention on prefill_attention.cu's flash kernels: the trunk and its branches (the tower's: cuda/vit.zig).
const Tree = struct {
    const sym = "_ZN20tf_prefill_attention11tree_kernelILi64ELi8ELi4ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_PKiiiiiif";
    const dim = 64;
    const heads_per_block = 4;
    const rows_per_block = 32;
    const smem: u32 = 32768; // eight 32-key slots of 64 dims
};

const threads = 256;
