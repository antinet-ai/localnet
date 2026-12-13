// GGUF projections read as stored: Q4_0, Q8_0, Q4_K and Q6_K blocks, bf16 inputs and outputs, fp32 sums.
#include <metal_stdlib>
using namespace metal;

// K inputs, N outputs, R input rows, OUT's row pitch LD.
struct TfGgArgs { int K, N, R, LD; };

inline float tf_gg_half(const device uchar* p) { return float(*(const device half*)p); }

// 8 bf16 at p (16-byte aligned) as fp32.
inline void tf_gg_x8(const device bfloat* p, thread float* f) {
  const uint4 v = *(const device uint4*)p;
  for (int e = 0; e < 4; e++) {
    f[2 * e] = as_type<float>(v[e] << 16);
    f[2 * e + 1] = as_type<float>(v[e] & 0xFFFF0000u);
  }
}

// Q4_K's 6-bit scale and min of sub-block j.
inline uchar2 tf_gg_sm(const device uchar* s, int j) {
  if (j < 4) return uchar2(s[j] & 63, s[j + 4] & 63);
  return uchar2((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4));
}

// Each type: QK weights in BYTES bytes; LPB lanes share a block in the row kernel, each lane's dot over its part;
// run16 writes weights [16 r, 16 r + 16) in element order.
struct tf_gg_q4_0 {
  static constant constexpr int QK = 32, BYTES = 18, LPB = 2;
  // lane il: bytes 8il..8il+7, low nibbles weights 8il + j, high 16 + 8il + j; xv[16] holds the 16 inputs' sum
  static constant constexpr int LX = 17;
  static inline void loadx(const device bfloat* x, int il, thread float* xv) {
    tf_gg_x8(x + il * 8, xv);
    tf_gg_x8(x + 16 + il * 8, xv + 8);
    float t = 0.0f;
    for (int j = 0; j < 16; j++) t += xv[j];
    xv[16] = t;
  }
  static inline float dot(const device uchar* b, int il, thread const float* xv) {
    const device ushort* q = (const device ushort*)(b + 2 + il * 8);
    float s = 0.0f;
    for (int j = 0; j < 4; j++) {
      const uint v = q[j];
      s = fma(float(v & 15u), xv[2 * j], s);
      s = fma(float((v >> 8) & 15u), xv[2 * j + 1], s);
      s = fma(float((v >> 4) & 15u), xv[8 + 2 * j], s);
      s = fma(float(v >> 12), xv[8 + 2 * j + 1], s);
    }
    return tf_gg_half(b) * (s - 8.0f * xv[16]);
  }
  static inline float2 pair(const device uchar* b, int e) {
    const float d = tf_gg_half(b);
    const int sh = 4 * (e / 16);
    const uint v0 = b[2 + e % 16], v1 = b[2 + e % 16 + 1];
    return float2(d * (float((v0 >> sh) & 15u) - 8.0f), d * (float((v1 >> sh) & 15u) - 8.0f));
  }
  static inline void run16(const device uchar* b, int r, thread float* o) {
    const float d = tf_gg_half(b);
    for (int j = 0; j < 16; j++) {
      const uint v = b[2 + j];
      o[j] = d * float(int(r == 0 ? (v & 15u) : (v >> 4)) - 8);
    }
  }
};

struct tf_gg_q8_0 {
  static constant constexpr int QK = 32, BYTES = 34, LPB = 2, LX = 16;
  static inline void loadx(const device bfloat* x, int il, thread float* xv) {
    tf_gg_x8(x + il * 16, xv);
    tf_gg_x8(x + il * 16 + 8, xv + 8);
  }
  static inline float dot(const device uchar* b, int il, thread const float* xv) {
    const device char* q = (const device char*)(b + 2) + il * 16;
    float s = 0.0f;
    for (int j = 0; j < 16; j++) s = fma(float(q[j]), xv[j], s);
    return tf_gg_half(b) * s;
  }
  static inline float2 pair(const device uchar* b, int e) {
    const float d = tf_gg_half(b);
    const device char* q = (const device char*)(b + 2);
    return float2(d * float(q[e]), d * float(q[e + 1]));
  }
  static inline void run16(const device uchar* b, int r, thread float* o) {
    const float d = tf_gg_half(b);
    const device char* q = (const device char*)(b + 2) + r * 16;
    for (int j = 0; j < 16; j++) o[j] = d * float(q[j]);
  }
};

struct tf_gg_q4_k {
  static constant constexpr int QK = 256, BYTES = 144, LPB = 8;
  // lane il: chunk c = il / 2, half p = il % 2: qs bytes 32c + 16p .. + 15, low nibbles weights 64c + 16p + j,
  // high 64c + 32 + 16p + j; xv[32] and xv[33] hold the two runs' input sums
  static constant constexpr int LX = 34;
  static inline void loadx(const device bfloat* x, int il, thread float* xv) {
    const device bfloat* y = x + (il / 2) * 64 + (il % 2) * 16;
    tf_gg_x8(y, xv);
    tf_gg_x8(y + 8, xv + 8);
    tf_gg_x8(y + 32, xv + 16);
    tf_gg_x8(y + 40, xv + 24);
    float a = 0.0f, c = 0.0f;
    for (int j = 0; j < 16; j++) { a += xv[j]; c += xv[16 + j]; }
    xv[32] = a;
    xv[33] = c;
  }
  static inline float dot(const device uchar* b, int il, thread const float* xv) {
    const int c = il / 2;
    const uchar2 lo = tf_gg_sm(b + 4, 2 * c), hi = tf_gg_sm(b + 4, 2 * c + 1);
    const uint4 q = *(const device uint4*)(b + 16 + c * 32 + (il % 2) * 16);
    float sl = 0.0f, sh = 0.0f;
    for (int e = 0; e < 4; e++) {
      const uint v = q[e];
      for (int t = 0; t < 4; t++) {
        sl = fma(float((v >> (8 * t)) & 15u), xv[4 * e + t], sl);
        sh = fma(float((v >> (8 * t + 4)) & 15u), xv[16 + 4 * e + t], sh);
      }
    }
    const float d = tf_gg_half(b), dmin = tf_gg_half(b + 2);
    return d * (float(lo.x) * sl + float(hi.x) * sh) - dmin * (float(lo.y) * xv[32] + float(hi.y) * xv[33]);
  }
  static inline float2 pair(const device uchar* b, int e) {
    const int j = e / 32, c = e / 64, hi = j % 2, l = e % 32;
    const uchar2 sm = tf_gg_sm(b + 4, j);
    const float d = tf_gg_half(b) * float(sm.x), m = tf_gg_half(b + 2) * float(sm.y);
    const device uchar* q = b + 16 + c * 32 + l;
    const int sh = 4 * hi;
    return float2(d * float((uint(q[0]) >> sh) & 15u) - m, d * float((uint(q[1]) >> sh) & 15u) - m);
  }
  static inline void run16(const device uchar* b, int r, thread float* o) {
    const int c = r / 4, hi = (r / 2) % 2, part = r % 2;
    const uchar2 sm = tf_gg_sm(b + 4, 2 * c + hi);
    const float d = tf_gg_half(b) * float(sm.x), m = tf_gg_half(b + 2) * float(sm.y);
    const device uchar* q = b + 16 + c * 32 + part * 16;
    for (int j = 0; j < 16; j++) o[j] = d * float(hi == 0 ? (q[j] & 15) : (q[j] >> 4)) - m;
  }
};

struct tf_gg_q6_k {
  static constant constexpr int QK = 256, BYTES = 210, LPB = 8;
  // lane il: half n = il / 4, l = 8 (il % 4) .. + 7 of each of its four 32-weight groups
  static constant constexpr int LX = 32;
  static inline void loadx(const device bfloat* x, int il, thread float* xv) {
    const device bfloat* y = x + (il / 4) * 128 + (il % 4) * 8;
    for (int g = 0; g < 4; g++) tf_gg_x8(y + 32 * g, xv + 8 * g);
  }
  static inline float dot(const device uchar* b, int il, thread const float* xv) {
    const int n = il / 4, l0 = (il % 4) * 8, is = l0 / 16;
    const device uchar* ql = b + n * 64;
    const device uchar* qh = b + 128 + n * 32;
    const device char* sc = (const device char*)(b + 192) + n * 8;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int j = 0; j < 8; j++) {
      const int l = l0 + j;
      const uint a = ql[l], c = ql[l + 32], h = qh[l];
      t0 = fma(float(int((a & 15u) | ((h & 3u) << 4)) - 32), xv[j], t0);
      t1 = fma(float(int((c & 15u) | (((h >> 2) & 3u) << 4)) - 32), xv[8 + j], t1);
      t2 = fma(float(int((a >> 4) | (((h >> 4) & 3u) << 4)) - 32), xv[16 + j], t2);
      t3 = fma(float(int((c >> 4) | (((h >> 6) & 3u) << 4)) - 32), xv[24 + j], t3);
    }
    return tf_gg_half(b + 208) * (float(sc[is]) * t0 + float(sc[is + 2]) * t1 + float(sc[is + 4]) * t2 + float(sc[is + 6]) * t3);
  }
  static inline float2 pair(const device uchar* b, int e) {
    const int n = e / 128, r = e % 128, g = r / 32, l = r % 32;
    const device uchar* ql = b + n * 64 + l + (g & 1) * 32;
    const device uchar* qh = b + 128 + n * 32 + l;
    const float d = tf_gg_half(b + 208) * float(((const device char*)(b + 192))[n * 8 + l / 16 + 2 * g]);
    const int sl = 4 * (g >> 1), shh = 2 * g;
    const int q0 = int(((uint(ql[0]) >> sl) & 15u) | (((uint(qh[0]) >> shh) & 3u) << 4)) - 32;
    const int q1 = int(((uint(ql[1]) >> sl) & 15u) | (((uint(qh[1]) >> shh) & 3u) << 4)) - 32;
    return float2(d * float(q0), d * float(q1));
  }
  static inline void run16(const device uchar* b, int r, thread float* o) {
    const int n = r / 8, g = (r / 2) % 4, part = r % 2;
    const device uchar* ql = b + n * 64;
    const device uchar* qh = b + 128 + n * 32;
    const float d = tf_gg_half(b + 208) * float(((const device char*)(b + 192))[n * 8 + part + 2 * g]);
    for (int j = 0; j < 16; j++) {
      const int l = part * 16 + j;
      const uint low = g == 0 ? (ql[l] & 15u) : g == 1 ? (ql[l + 32] & 15u) : g == 2 ? (ql[l] >> 4) : (ql[l + 32] >> 4);
      o[j] = d * float(int(low | (((uint(qh[l]) >> (2 * g)) & 3u) << 4)) - 32);
    }
  }
};

// Rows of W: NR per simdgroup, 2 simdgroups a threadgroup; RR input rows a dispatch row (tg.y). Lanes split each W row's
// blocks LPB to a block; their sums meet in simd_sum. W is read once per RR input rows.
template <typename B, int RR>
[[kernel]] void tf_gg_mv(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                         constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                         uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int NR = 4, PER = 32 / B::LPB;
  const int K = a.K, N = a.N, R = a.R;
  const int nblk = K / B::QK;
  const size_t rowbytes = size_t(nblk) * B::BYTES;
  const int row0 = (int(tg.x) * 2 + int(sgi)) * NR;
  const int x0 = int(tg.y) * RR;
  if (row0 >= N) return; // a whole simdgroup past the last row
  const int il = int(lane) % B::LPB, bi = int(lane) / B::LPB;
  float acc[RR][NR];
  for (int r = 0; r < RR; r++)
    for (int n = 0; n < NR; n++) acc[r][n] = 0.0f;
  for (int blk = bi; blk < nblk; blk += PER) {
    const device uchar* wb = W + size_t(row0) * rowbytes + size_t(blk) * B::BYTES;
    for (int r = 0; r < RR; r++) {
      float xv[B::LX];
      B::loadx(X + size_t(min(x0 + r, R - 1)) * K + size_t(blk) * B::QK, il, xv);
      for (int n = 0; n < NR; n++) acc[r][n] += B::dot(wb + size_t(min(n, N - 1 - row0)) * rowbytes, il, xv);
    }
  }
  for (int r = 0; r < RR; r++) {
    for (int n = 0; n < NR; n++) {
      const float s = simd_sum(acc[r][n]);
      if (lane == 0 && x0 + r < R && row0 + n < N) OUT[size_t(x0 + r) * a.LD + row0 + n] = bfloat(s);
    }
  }
}

// A prompt chunk: 64 W rows by 32 input rows a threadgroup of 4 simdgroups, K in steps of 32 through threadgroup half
// tiles; each simdgroup owns a 32 x 16 corner of the 64 x 32 output in 8 x 8 matrices.
template <typename B>
[[kernel]] void tf_gg_mm(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                         constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                         uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int BN = 64, BM = 32, BK = 32, PAD = 8;
  threadgroup half sw[BN * (BK + PAD)];
  threadgroup half sx[BM * (BK + PAD)];
  threadgroup float so[4 * 32 * 16];
  const int K = a.K, N = a.N, R = a.R;
  const int nblk = K / B::QK;
  const size_t rowbytes = size_t(nblk) * B::BYTES;
  const int n0 = int(tg.x) * BN, m0 = int(tg.y) * BM;
  const int wn = (int(sgi) % 2) * 32, wm = (int(sgi) / 2) * 16;
  simdgroup_matrix<float, 8, 8> acc[2][4];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
  const int wrow = int(tid) / 2, wpart = int(tid) % 2;
  const int xrow = int(tid) / 4, xcol = (int(tid) % 4) * 8;
  for (int k0 = 0; k0 < K; k0 += BK) {
    {
      const int row = min(n0 + wrow, N - 1);
      const int e = k0 + wpart * 16;
      const device uchar* wb = W + size_t(row) * rowbytes + size_t(e / B::QK) * B::BYTES;
      thread float v[16];
      B::run16(wb, (e % B::QK) / 16, v);
      for (int j = 0; j < 16; j++) sw[wrow * (BK + PAD) + wpart * 16 + j] = half(v[j]);
    }
    {
      const int r = min(m0 + xrow, R - 1);
      const device bfloat* xp = X + size_t(r) * K + k0 + xcol;
      for (int j = 0; j < 8; j++) sx[xrow * (BK + PAD) + xcol + j] = half(float(xp[j]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_matrix<half, 8, 8> xm[2], wm8[4];
      for (int i = 0; i < 2; i++) simdgroup_load(xm[i], sx + (wm + 8 * i) * (BK + PAD) + kk, BK + PAD);
      for (int j = 0; j < 4; j++) simdgroup_load(wm8[j], sw + (wn + 8 * j) * (BK + PAD) + kk, BK + PAD, ulong2(0, 0), true);
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], xm[i], wm8[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* mine = so + int(sgi) * 32 * 16;
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], mine + (8 * i) * 32 + 8 * j, 32);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const uint lane = tid % 32;
  for (int idx = int(lane); idx < 16 * 32; idx += 32) {
    const int i = idx / 32, j = idx % 32;
    const int r = m0 + wm + i, n = n0 + wn + j;
    if (r < R && n < N) OUT[size_t(r) * a.LD + n] = bfloat(mine[i * 32 + j]);
  }
}


// Windows of 2 to 16 input rows: C^T = W X^T on 8 x 8 simdgroup matrices, each lane decoding only the two weights its
// matrix element needs, so the weights are read and decoded once for all the rows. NT W tiles a simdgroup, RT X tiles;
// the threadgroup's SGS simdgroups split K in 8-wide chunks and add their sums in threadgroup memory.
template <typename B, int NT, int RT>
[[kernel]] void tf_gg_mw(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                         constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                         uint sgi [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int K = a.K, N = a.N, R = a.R, SGS = int(sgs), sg = int(sgi);
  const int nblk = K / B::QK;
  const size_t rowbytes = size_t(nblk) * B::BYTES;
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int n0 = int(tg.x) * 8 * NT, x0 = int(tg.y) * 8 * RT;
  const device uchar* wr[NT];
  for (int t = 0; t < NT; t++) wr[t] = W + size_t(min(n0 + 8 * t + fm, N - 1)) * rowbytes;
  const device bfloat* xr[RT][2];
  for (int r = 0; r < RT; r++) {
    xr[r][0] = X + size_t(min(x0 + 8 * r + fn, R - 1)) * K;
    xr[r][1] = X + size_t(min(x0 + 8 * r + fn + 1, R - 1)) * K;
  }
  simdgroup_matrix<float, 8, 8> P[NT][RT];
  for (int t = 0; t < NT; t++)
    for (int r = 0; r < RT; r++) P[t][r] = simdgroup_matrix<float, 8, 8>(0.0f);
  for (int k0 = sg * 8; k0 < K; k0 += 8 * SGS) {
    const int blk = k0 / B::QK, e = k0 % B::QK;
    simdgroup_matrix<float, 8, 8> bx[RT];
    for (int r = 0; r < RT; r++) {
      bx[r].thread_elements()[0] = float(xr[r][0][k0 + fm]);
      bx[r].thread_elements()[1] = float(xr[r][1][k0 + fm]);
    }
    for (int t = 0; t < NT; t++) {
      const float2 w = B::pair(wr[t] + size_t(blk) * B::BYTES, e + fn);
      simdgroup_matrix<float, 8, 8> aw;
      aw.thread_elements()[0] = w.x;
      aw.thread_elements()[1] = w.y;
      for (int r = 0; r < RT; r++) simdgroup_multiply_accumulate(P[t][r], aw, bx[r], P[t][r]);
    }
  }
  threadgroup float red[16 * NT * RT * 64];
  for (int t = 0; t < NT; t++)
    for (int r = 0; r < RT; r++) {
      threadgroup float* at = red + ((sg * NT + t) * RT + r) * 64;
      at[2 * int(lane)] = P[t][r].thread_elements()[0];
      at[2 * int(lane) + 1] = P[t][r].thread_elements()[1];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (int t = 0; t < NT; t++)
    for (int r = 0; r < RT; r++)
      for (int h = 0; h < 2; h++) {
        float v = 0.0f;
        for (int q = 0; q < SGS; q++) v += red[((q * NT + t) * RT + r) * 64 + 2 * int(lane) + h];
        const int wrow = n0 + 8 * t + fm, xrow = x0 + 8 * r + fn + h;
        if (wrow < N && xrow < R) OUT[size_t(xrow) * a.LD + wrow] = bfloat(v);
      }
}

struct TfGgEmbedArgs { uint rows, width; };

// The embedding rows of the token ids, 16 weights a thread, into the bf16 residual.
template <typename B>
[[kernel]] void tf_gg_embed(const device uint* ids [[buffer(0)]], const device uchar* W [[buffer(1)]],
                            constant TfGgEmbedArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                            uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width / 16 || p.y >= a.rows) return;
  const size_t rowbytes = size_t(a.width / B::QK) * B::BYTES;
  const int e = int(p.x) * 16;
  const device uchar* wb = W + size_t(ids[p.y]) * rowbytes + size_t(e / B::QK) * B::BYTES;
  thread float v[16];
  B::run16(wb, (e % B::QK) / 16, v);
  for (int j = 0; j < 16; j++) OUT[size_t(p.y) * a.width + e + j] = bfloat(v[j]);
}

#define TF_GG_MV(T, RR) template [[host_name("tf_gg_mv_" #T "_" #RR)]] [[kernel]] void tf_gg_mv<tf_gg_##T, RR>( \
  const device bfloat*, const device uchar*, constant TfGgArgs&, device bfloat*, uint, uint, uint2);
#define TF_GG_MW(T, NT, RT) template [[host_name("tf_gg_mw_" #T "_" #NT "_" #RT)]] [[kernel]] void tf_gg_mw<tf_gg_##T, NT, RT>( \
  const device bfloat*, const device uchar*, constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);
#define TF_GG_TYPE(T) TF_GG_MV(T, 1) TF_GG_MV(T, 2) TF_GG_MV(T, 4) TF_GG_MV(T, 8) \
  TF_GG_MW(T, 1, 1) TF_GG_MW(T, 2, 1) TF_GG_MW(T, 4, 1) TF_GG_MW(T, 1, 2) TF_GG_MW(T, 2, 2) TF_GG_MW(T, 4, 2) \
  template [[host_name("tf_gg_mm_" #T)]] [[kernel]] void tf_gg_mm<tf_gg_##T>(const device bfloat*, const device uchar*, \
    constant TfGgArgs&, device bfloat*, uint, uint, uint2); \
  template [[host_name("tf_gg_embed_" #T)]] [[kernel]] void tf_gg_embed<tf_gg_##T>(const device uint*, \
    const device uchar*, constant TfGgEmbedArgs&, device bfloat*, uint2);
TF_GG_TYPE(q4_0)
TF_GG_TYPE(q8_0)
TF_GG_TYPE(q4_k)
TF_GG_TYPE(q6_k)
