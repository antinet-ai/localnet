//! The registered launches gate 5 checks: each one's threads and memory, and the limits its compiles recorded.
const std = @import("std");
const limits = @import("limits.zig");
const M = limits.MetalLaunch;
const U = limits.Usage;
const joins = @import("registry_joins.zig");
/// A CUDA launch and what nvcc made of it for the five recorded SMs (sms' order; regs 0: none).
const target = @import("registry_target.zig");
pub const TargetDecision = target.TargetDecision;
pub const targetDecision = target.targetDecision;
const group_symbol = "_ZN12tf_qmm_group12group_kernelILi64ELi16ELi64ELi1ELi4ELi8ELb0ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfNS_5PartsEiiiii";
const gemv_symbol = "_ZN12tf_lane_gemv11gemv_kernelILi64ELi64ELi8EEEvPK13__nv_bfloat16PKfNS_4PartEiii";
const prompt_symbol = "_ZN11tf_prompt1613prompt_kernelILi{d}ELi128ELi128ELi2ELi2ELi2ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPviiiiii";
const prompt_smallm_symbol = "_ZN11tf_prompt1613prompt_kernelILi1ELi16ELi128ELi1ELi4ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii";
const lean_symbol = "_ZN11tf_prompt1611prompt_leanILi0ELi128ELi256ELi1ELi8ELi3ELi{d}EEEvPK13__nv_bfloat16PKhS5_fPviiiiiiS5_S5_fPKi";
const qmmf_f32_symbol = "_ZN7tf_qmmf11qmmf_kernelILi0ELi{d}ELi64ELi1ELi4ELi4ELb1ELb{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii";
const vision80_symbol = "_ZN20tf_prefill_attention13vision_kernelILi80ELi8EEEvPK13__nv_bfloat16PS1_iif";
const full72_symbol = "_ZN20tf_prefill_attention11full_kernelILi72ELi8ELi8EEEvPK13__nv_bfloat16PS1_iif";
/// CUDA kernels as launched; tf-cuda-test kernel-contract-limits re-derives the usage records.
pub const metal = joins.metal_before ++ [_]M{
    .{ .name = "qwen3 heads q3_head_norm", .threads = 128, .tg_memory = 16, .offline = false },
    .{ .name = "contract masked values tf_masked_control", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "softmax tf_softmax_bf16", .threads = 1024, .tg_memory = 256, .m1 = 1024, .m2 = 1024 },
    .{ .name = "rms tf_rms_norm_bf16", .threads = 1024, .tg_memory = 144, .m1 = 1024, .m2 = 1024 },
    .{ .name = "top-k tf_bf16_topk", .threads = 256, .tg_memory = 4096, .m1 = 768, .m2 = 768 },
    .{ .name = "top-k tf_bf16_topk_max", .threads = 256, .tg_memory = 4112, .m1 = 1024, .m2 = 1024 },
    .{ .name = "top-k tf_bf16_topk_span", .threads = 256, .tg_memory = 4096, .m1 = 704, .m2 = 704 },
    .{ .name = "top-k tf_bf16_topk_merge", .threads = 256, .tg_memory = 4096, .m1 = 1024, .m2 = 1024 },
    .{ .name = "row projection q4 g64 tf_row_projection_q4_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "row projection q6 g32 tf_row_projection_q6_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "row projection q8 g64 tf_row_projection_q8_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "row projection q3 g32 tf_row_projection_q3_f32", .threads = 64, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "affine_mm q4 g64 tf_affine_row_sums", .threads = 64, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "affine_mm q4 g64 tf_affine_mm", .threads = 128, .tg_memory = 9728, .offline = false },
    .{ .name = "affine_mm q8 g32 tf_affine_mm", .threads = 128, .tg_memory = 10240, .offline = false },
    .{ .name = "simd_qmm tf_sq_mma_16_4_1", .threads = 512, .tg_memory = 16384, .m1 = 576, .m2 = 576, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mma_16_2_2", .threads = 512, .tg_memory = 16384, .m1 = 448, .m2 = 448, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mma_8_4_1", .threads = 256, .tg_memory = 8192, .m1 = 576, .m2 = 576, .adapts = true },
    .{ .name = "simd_qmm tf_sq_mma_8_4_2", .threads = 256, .tg_memory = 16384, .m1 = 576, .m2 = 576, .adapts = true },
    .{ .name = "simd_qmm_bits tf_sqw_mma_q3_16_4_1", .threads = 512, .tg_memory = 16384, .adapts = true, .m1 = 512, .m2 = 512 },
    .{ .name = "simd_qmm_bits tf_sqw_mma_q6_16_4_1", .threads = 512, .tg_memory = 16384, .adapts = true, .m1 = 512, .m2 = 512 },
    .{ .name = "simd_qmm_bits tf_sqw_mma_q8_16_4_1", .threads = 512, .tg_memory = 16384, .adapts = true, .m1 = 224, .m2 = 224 },
    .{ .name = "lane order q5 tf_lane_order_q5", .threads = 256, .tg_memory = 1280, .m1 = 1024, .m2 = 1024 },
    .{ .name = "lane order q6 tf_lane_order_q6", .threads = 256, .tg_memory = 1536, .m1 = 1024, .m2 = 1024 },
    .{ .name = "lane order q8 tf_lane_order_q8", .threads = 256, .tg_memory = 2048, .m1 = 1024, .m2 = 1024 },
    .{ .name = "lane projection q6 g32 sk1 tf_lane", .threads = 32, .tg_memory = 3072, .offline = false },
    .{ .name = "lane projection q6 g32 sk4 tf_lane", .threads = 128, .tg_memory = 10240, .offline = false },
    .{ .name = "lane projection q5 g64 reg sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q5 g64 reg sk8 tf_lane_reg", .threads = 256, .tg_memory = 14336, .offline = false },
    .{ .name = "lane projection q6 g64 reg sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q6 g64 reg sk8 tf_lane_reg", .threads = 256, .tg_memory = 14336, .offline = false },
    .{ .name = "lane projection q8 g64 reg sk1 tf_lane_reg", .threads = 32, .tg_memory = 0, .offline = false },
    .{ .name = "lane projection q8 g64 reg sk8 tf_lane_reg", .threads = 256, .tg_memory = 14336, .offline = false },
    .{ .name = "tile_qmm q4 tf_tile_qmm_q4", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped q4 tf_tile_qmm_grouped_q4", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped glu q4 tf_tile_qmm_grouped_glu_q4", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm twin q4 tf_tile_qmv_q4", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 448, .m2 = 448 },
    .{ .name = "tile_qmm twin indexed q4 tf_tile_qmv_indexed_q4", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin glu q4 tf_tile_qmv_glu_q4", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin few q4 tf_tile_qmv_few_q4", .threads = 64, .tg_memory = 16, .dynamic = 10240, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm window rows q4 tf_tile_qmv_rows_q4", .threads = 64, .tg_memory = 4096, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin by expert q4 tf_tile_qmv_grouped_q4", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm twin by expert glu q4 tf_tile_qmv_grouped_glu_q4", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm q6 tf_tile_qmm_q6", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped q6 tf_tile_qmm_grouped_q6", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped glu q6 tf_tile_qmm_grouped_glu_q6", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm twin q6 tf_tile_qmv_q6", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin indexed q6 tf_tile_qmv_indexed_q6", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin glu q6 tf_tile_qmv_glu_q6", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 640, .m2 = 640 },
    .{ .name = "tile_qmm twin few q6 tf_tile_qmv_few_q6", .threads = 64, .tg_memory = 16, .dynamic = 10240, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm window rows q6 tf_tile_qmv_rows_q6", .threads = 64, .tg_memory = 4096, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin by expert q6 tf_tile_qmv_grouped_q6", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 448, .m2 = 448 },
    .{ .name = "tile_qmm twin by expert glu q6 tf_tile_qmv_grouped_glu_q6", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 384, .m2 = 384 },
    .{ .name = "tile_qmm q8 tf_tile_qmm_q8", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped q8 tf_tile_qmm_grouped_q8", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm grouped glu q8 tf_tile_qmm_grouped_glu_q8", .threads = 128, .tg_memory = 11008, .reserved = 128 },
    .{ .name = "tile_qmm twin q8 tf_tile_qmv_q8", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 896, .m2 = 896 },
    .{ .name = "tile_qmm twin indexed q8 tf_tile_qmv_indexed_q8", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 896, .m2 = 896 },
    .{ .name = "tile_qmm twin glu q8 tf_tile_qmv_glu_q8", .threads = 64, .tg_memory = 0, .dynamic = 10240, .m1 = 832, .m2 = 832 },
    .{ .name = "tile_qmm twin few q8 tf_tile_qmv_few_q8", .threads = 64, .tg_memory = 16, .dynamic = 10240, .m1 = 512, .m2 = 512 },
    .{ .name = "tile_qmm window rows q8 tf_tile_qmv_rows_q8", .threads = 64, .tg_memory = 4096, .m1 = 576, .m2 = 576 },
    .{ .name = "tile_qmm twin by expert q8 tf_tile_qmv_grouped_q8", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 448, .m2 = 448 },
    .{ .name = "tile_qmm twin by expert glu q8 tf_tile_qmv_grouped_glu_q8", .threads = 64, .tg_memory = 32, .dynamic = 5120, .m1 = 384, .m2 = 384 },
    .{ .name = "tile_qmm work list tf_tile_qmm_work", .threads = 1, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "tile_qmm twin picks by expert tf_tile_qmv_group", .threads = 128, .tg_memory = 1024, .m1 = 1024, .m2 = 1024 },
    .{ .name = "tile_qmm group sums tf_tile_xsum", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "glm hc_expand_10 custom_kernel_tf_glm5_fused_hc_expand_cc77af98f2__4096_1_0_0_0_bfloat16_t_bfloat16_t_float_float_floatc_bfloat16_t_float_float", .threads = 1024, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "glm gather glm_gather_glu", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "glm gather glm_gather_down", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "glm gather glm_rows_bf16_nax", .threads = 256, .tg_memory = 5120, .m1 = 1024, .m2 = 1024, .offline = false },
    .{ .name = "h3 rows in h3_rows_in", .threads = 1024, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 modulated norm h3_norm", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 gated add h3_gate_add", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 pooled branch mix h3_gate_mix", .threads = 256, .tg_memory = 0, .m1 = 928, .m2 = 928 },
    .{ .name = "h3 SwiGLU h3_swiglu", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 final norm h3_final_norm", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 rows out h3_rows_out", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 head layout h3_heads", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 tile means h3_pool", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 tile scores h3_tile_scores", .threads = 256, .tg_memory = 0, .m1 = 928, .m2 = 928 },
    .{ .name = "h3 tile top-k h3_topk", .threads = 32, .tg_memory = 288, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 pooled branch h3_coarse", .threads = 32, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 AdaLN tables h3_modulation", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "h3 routed attention h3_attention", .threads = 256, .tg_memory = 25856, .offline = false },
    .{ .name = "h3 gemm whole custom_kernel_tf_gemm_nax_bf16_n_t_t_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "h3 gemm ragged custom_kernel_tf_gemm_nax_bf16_n_t_n_t_n_64_128_256_2_4_bfloat16_t_bfloat16_t_int32_t_bfloat16_t", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "h3 product 32x64 h3_gemm_32x64", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "h3 product 32x64 ragged h3_gemm_32x64_ragged", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "h3 product swiglu h3_gemm_32x32_swiglu", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "h3 product swiglu ragged h3_gemm_32x32_swiglu_ragged", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "metal vision heads g4v_heads", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal vision heads s5v_heads", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_00", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_01", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_10", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_bf16_nt_11", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_00", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_01", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_10", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nt_11", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_00", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_01", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_10", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_gemm_f32_nn_11", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_embed", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_layer_norm", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen vision qwv_qkv", .threads = 216, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_softmax", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen vision qwv_heads", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_bias_gelu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_residual", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen vision qwv_bias", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_mod_norm", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen image qi_text_norm", .threads = 256, .tg_memory = 144, .reserved = 256 },
    .{ .name = "qwen image qi_gelu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_qk", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_prefix", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_gate_add", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_swiglu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "qwen image qi_attention_full_00", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_full_01", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_full_10", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_full_11", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_00", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_01", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_10", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen image qi_attention_causal_11", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "qwen27 copy q27_take", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_rows_r1", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 dense d3_rows_r8", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 dense d3_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 dense d3_add_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 dense d3_embed_backbone", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_swiglu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_moe_combine", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 dense d3_tower_mix", .threads = 256, .tg_memory = 8320, .reserved = 256 },
    .{ .name = "drama3 gdn d3_conv_silu", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 gdn d3_gdn", .threads = 128, .tg_memory = 1536, .reserved = 128 },
    .{ .name = "drama3 gdn d3_gated_norm", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 attn d3_qk_rope", .threads = 256, .tg_memory = 1152, .reserved = 256 },
    .{ .name = "drama3 attn d3_attn", .threads = 256, .tg_memory = 8256, .reserved = 256 },
    .{ .name = "drama3 moe d3_router", .threads = 256, .tg_memory = 256, .reserved = 256 },
    .{ .name = "drama3 moe d3_act_quant", .threads = 128, .tg_memory = 128, .reserved = 128 },
    .{ .name = "drama3 moe d3_plan", .threads = 1024, .tg_memory = 1024, .reserved = 1024 },
    .{ .name = "drama3 moe d3_expert_up", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 moe d3_expert_down", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 nvfp4 d3_nvfp4_up", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 nvfp4 d3_nvfp4_down", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "drama3 nvfp4 d3_router_compact", .threads = 256, .tg_memory = 256, .reserved = 256 },
    .{ .name = "drama3 nvfp4 d3_nvfp4_combine", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 guidance d3_cfg_mix", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 sample d3_argmax", .threads = 1024, .tg_memory = 256, .reserved = 1024 },
    .{ .name = "drama3 sample d3_sample_main", .threads = 256, .tg_memory = 3632, .reserved = 256 },
    .{ .name = "drama3 sample d3_sample_code", .threads = 256, .tg_memory = 3632, .reserved = 256 },
    .{ .name = "drama3 sample d3_finish_frame", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "drama3 sample d3_next_input", .threads = 32, .tg_memory = 0, .reserved = 32 },
    .{ .name = "drama3 sample d3_copy_i32", .threads = 64, .tg_memory = 0, .reserved = 64 },
    .{ .name = "drama3 codec c_gemm", .threads = 256, .tg_memory = 8192, .reserved = 256 },
    .{ .name = "drama3 codec c_vq_gather", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_vq_encode", .threads = 256, .tg_memory = 400, .reserved = 256 },
    .{ .name = "drama3 codec c_rmsnorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 codec c_layernorm", .threads = 256, .tg_memory = 128, .reserved = 256 },
    .{ .name = "drama3 codec c_rope_kv", .threads = 512, .tg_memory = 0, .reserved = 512 },
    .{ .name = "drama3 codec c_attn", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_add_gamma", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_silu_mul", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_gelu", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_bias", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_snake", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_dwconv7", .threads = 256, .tg_memory = 0, .reserved = 256 },
    .{ .name = "drama3 codec c_copy", .threads = 256, .tg_memory = 0, .reserved = 256 },
};
/// Gate 5's planted Metal controls: a launch past M1/M2's compiled limit (#708's class), 36 KiB of threadgroup memory.
pub const metal_controls = [_]M{
    .{ .name = "control: row projection q4 g64 at 1024 threads tf_row_projection_q4_f32", .threads = 1024, .tg_memory = 0, .m1 = 512, .m2 = 512 },
    .{ .name = "control: 36 KiB tf_ctl_big_tg", .threads = 256, .tg_memory = 36 * 1024 },
};
/// Every Metal launch's problems on every family we serve, printed; returns how many.
pub fn checkMetal(a: std.mem.Allocator, list: []const M, quiet: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var n: usize = 0;
    for (list) |l| for (limits.apple) |f| {
        n += try limits.metal(l, f, &out, a);
    };
    if (!quiet and out.items.len > 0) std.debug.print("{s}", .{out.items});
    return n;
}
test "the registered launches fit every Apple family, and each planted control breaks one" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 0), try checkMetal(a, &metal, false));
    for (metal_controls) |l| try std.testing.expect(try checkMetal(a, &.{l}, true) > 0);
}
const paging = @import("paging_pending.zig");
/// The Metal collector keeps measured slots and the restored vision declarations.
pub const all_metal = joins.all_metal;
const learning = @import("registry_learning.zig");
pub const gradient_pending = learning.gradient_pending;
pub const qwen_learning_pending = learning.qwen_learning_pending;
pub const glm_pending = @import("glm_sampling_pending.zig");
pub const repetition_sampling = @import("repetition_sampling_records.zig");
pub const sensenova_mhc = @import("sensenova_mhc_records.zig");

fn expectQvVisionTile(name: []const u8, usage: []const U) !void {
    const head_dim: u32 = if (std.mem.endsWith(u8, name, "64")) 64 else 72;
    const expected = 2 * 64 * head_dim * @sizeOf(u16);
    for (usage) |u| try std.testing.expectEqual(expected, u.static);
}
