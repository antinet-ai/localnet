//! lfm2.cu's glue kernels, one call each on a stream: bf16 activations, torch's bf16 rounding, fixed-order fp32 sums.

const threads = 256; // lfm2.cu's NT
const max_width = 16 * threads; // NT * MAXE
const lse_threads = 1024; // LT
const max_dim = 64; // 2 * HALF

fn int(x: usize) i32 {
    return @intCast(x);
}

fn blocks(n: usize, by: usize) usize {
    return (n + by - 1) / by;
}
