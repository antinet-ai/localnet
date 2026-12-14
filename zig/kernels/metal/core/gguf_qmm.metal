// GGUF projections read as stored: Q4_0, Q8_0, Q4_K and Q6_K blocks, bf16 inputs and outputs, fp32 sums.
#include <metal_stdlib>
using namespace metal;

#ifndef TF_GG_NR
#define TF_GG_NR 4
#endif

// K inputs, N outputs, R input rows, OUT's row pitch LD. Up to three matrices of the same type and K side by side:
// rows [0, N0) at W, [N0, N1) at W + O1 bytes, [N1, N) at W + O2 (one matrix: N0 = N1 = N). KS > 1 splits K over
// the grid's depth, each part's fp32 sums into a partials buffer that tf_gg_reduce adds up.
struct TfGgArgs { int K, N, R, LD, N0, N1, KS, PAD; long O1, O2; };

// W row r's bytes.
inline const device uchar* tf_gg_row(const device uchar* W, constant TfGgArgs& a, int r, size_t rowbytes) {
  if (r < a.N0) return W + size_t(r) * rowbytes;
  if (r < a.N1) return W + a.O1 + long(size_t(r - a.N0) * rowbytes);
  return W + a.O2 + long(size_t(r - a.N1) * rowbytes);
}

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
  // weights fn + 8i and fn + 8i + 1 (i < 4) of the 32 from element e0 (here the whole block)
  static inline void quad(const device uchar* b, int e0, int fn, thread float* w) {
    const float d = tf_gg_half(b);
    const uint lo = *(const device ushort*)(b + 2 + fn), hi = *(const device ushort*)(b + 2 + 8 + fn);
    w[0] = d * (float(lo & 15u) - 8.0f); w[1] = d * (float((lo >> 8) & 15u) - 8.0f);
    w[2] = d * (float(hi & 15u) - 8.0f); w[3] = d * (float((hi >> 8) & 15u) - 8.0f);
    w[4] = d * (float((lo >> 4) & 15u) - 8.0f); w[5] = d * (float(lo >> 12) - 8.0f);
    w[6] = d * (float((hi >> 4) & 15u) - 8.0f); w[7] = d * (float(hi >> 12) - 8.0f);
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
  static inline void quad(const device uchar* b, int e0, int fn, thread float* w) {
    const float d = tf_gg_half(b);
    const device char* q = (const device char*)(b + 2) + fn;
    for (int i = 0; i < 4; i++) { w[2 * i] = d * float(q[8 * i]); w[2 * i + 1] = d * float(q[8 * i + 1]); }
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
  // lane il = (iq, ir), iq = il / 4, ir = il % 4: bytes 8ir..8ir+7 of chunks iq and iq + 2, so sub-blocks 2iq, 2iq + 1
  // (weights 64iq + 8ir + j, + 32) and 2iq + 4, 2iq + 5 (+ 128, + 160); xv[32..35] hold each run's input sum
  static constant constexpr int LX = 36;
  static inline void loadx(const device bfloat* x, int il, thread float* xv) {
    const device bfloat* y = x + 64 * (il / 4) + 8 * (il % 4);
    tf_gg_x8(y, xv);
    tf_gg_x8(y + 32, xv + 8);
    tf_gg_x8(y + 128, xv + 16);
    tf_gg_x8(y + 160, xv + 24);
    for (int g = 0; g < 4; g++) {
      float t = 0.0f;
      for (int j = 0; j < 8; j++) t += xv[8 * g + j];
      xv[32 + g] = t;
    }
  }
  static inline float dot(const device uchar* b, int il, thread const float* xv) {
    const int iq = il / 4, ir = il % 4;
    // the four sub-blocks' 6-bit scales and mins from three 16-bit words, without branches
    const device ushort* s16 = (const device ushort*)(b + 4);
    const uint a = s16[iq], c = s16[iq + 2], e = s16[iq + 4];
    const uint sl = a & 0x3F3Fu, ml = c & 0x3F3Fu;
    const uint sh = (e & 0x0F0Fu) | ((a & 0xC0C0u) >> 2), mh = ((e >> 4) & 0x0F0Fu) | ((c & 0xC0C0u) >> 2);
    const device uint2* q = (const device uint2*)(b + 16 + 32 * iq + 8 * ir);
    const uint2 q0 = q[0], q2 = q[8]; // chunk iq, chunk iq + 2 (64 bytes on)
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < 8; j++) {
      const uint w0 = (j < 4 ? q0.x : q0.y) >> (8 * (j % 4));
      const uint w2 = (j < 4 ? q2.x : q2.y) >> (8 * (j % 4));
      s0 = fma(float(w0 & 15u), xv[j], s0);
      s1 = fma(float((w0 >> 4) & 15u), xv[8 + j], s1);
      s2 = fma(float(w2 & 15u), xv[16 + j], s2);
      s3 = fma(float((w2 >> 4) & 15u), xv[24 + j], s3);
    }
    const float d = tf_gg_half(b), dmin = tf_gg_half(b + 2);
    const float sc = float(sl & 0xFF) * s0 + float(sl >> 8) * s1 + float(sh & 0xFF) * s2 + float(sh >> 8) * s3;
    const float mn = float(ml & 0xFF) * xv[32] + float(ml >> 8) * xv[33] + float(mh & 0xFF) * xv[34] + float(mh >> 8) * xv[35];
    return d * sc - dmin * mn;
  }
  static inline void quad(const device uchar* b, int e0, int fn, thread float* w) {
    const int j = e0 / 32, c = j / 2, sh = 4 * (j % 2);
    const uchar2 sm = tf_gg_sm(b + 4, j);
    const float d = tf_gg_half(b) * float(sm.x), m = tf_gg_half(b + 2) * float(sm.y);
    const device uchar* q = b + 16 + c * 32 + fn;
    for (int i = 0; i < 4; i++) {
      const uint v = *(const device ushort*)(q + 8 * i);
      w[2 * i] = d * float((v >> sh) & 15u) - m;
      w[2 * i + 1] = d * float((v >> (8 + sh)) & 15u) - m;
    }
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
  static inline void quad(const device uchar* b, int e0, int fn, thread float* w) {
    const int t = e0 / 32, n = t / 4, g = t % 4;
    const device uchar* ql = b + n * 64 + (g & 1) * 32 + fn;
    const device uchar* qh = b + 128 + n * 32 + fn;
    const device char* sc = (const device char*)(b + 192) + n * 8 + 2 * g;
    const float d = tf_gg_half(b + 208);
    const float d0 = d * float(sc[0]), d1 = d * float(sc[1]);
    const int sl = 4 * (g >> 1), shh = 2 * g;
    for (int i = 0; i < 4; i++) {
      const uint lv = *(const device ushort*)(ql + 8 * i), hv = *(const device ushort*)(qh + 8 * i);
      const float dk = i < 2 ? d0 : d1;
      w[2 * i] = dk * float(int(((lv >> sl) & 15u) | (((hv >> shh) & 3u) << 4)) - 32);
      w[2 * i + 1] = dk * float(int(((lv >> (8 + sl)) & 15u) | (((hv >> (8 + shh)) & 3u) << 4)) - 32);
    }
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
                         uint sgi [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int NR = TF_GG_NR, PER = 32 / B::LPB;
  const int K = a.K, N = a.N, R = a.R, S = int(sgs), sg = int(sgi);
  const int nblk = K / B::QK;
  const size_t rowbytes = size_t(nblk) * B::BYTES;
  const int row0 = int(tg.x) * NR;
  const int x0 = int(tg.y) * RR;
  const int il = int(lane) % B::LPB, bi = int(lane) / B::LPB;
  float acc[RR][NR];
  for (int r = 0; r < RR; r++)
    for (int n = 0; n < NR; n++) acc[r][n] = 0.0f;
  // the threadgroup's simdgroups split each row's blocks: short chains, every row busy at once
  for (int blk = sg * PER + bi; blk < nblk; blk += PER * S) {
    for (int r = 0; r < RR; r++) {
      float xv[B::LX];
      B::loadx(X + size_t(min(x0 + r, R - 1)) * K + size_t(blk) * B::QK, il, xv);
      for (int n = 0; n < NR; n++) acc[r][n] += B::dot(tf_gg_row(W, a, min(row0 + n, N - 1), rowbytes) + size_t(blk) * B::BYTES, il, xv);
    }
  }
  threadgroup float red[8 * RR * NR];
  for (int r = 0; r < RR; r++)
    for (int n = 0; n < NR; n++) {
      const float v = simd_sum(acc[r][n]);
      if (lane == 0) red[(sg * RR + r) * NR + n] = v;
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (int i = int(lane); i < RR * NR; i += 32) {
    const int r = i / NR, n = i % NR;
    float v = 0.0f;
    for (int q = 0; q < S; q++) v += red[(q * RR + r) * NR + n];
    if (x0 + r < R && row0 + n < N) OUT[size_t(x0 + r) * a.LD + row0 + n] = bfloat(v);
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
  for (int t = 0; t < NT; t++) wr[t] = tf_gg_row(W, a, min(n0 + 8 * t + fm, N - 1), rowbytes);
  const device bfloat* xr[RT][2];
  for (int r = 0; r < RT; r++) {
    xr[r][0] = X + size_t(min(x0 + 8 * r + fn, R - 1)) * K;
    xr[r][1] = X + size_t(min(x0 + 8 * r + fn + 1, R - 1)) * K;
  }
  simdgroup_matrix<float, 8, 8> P[NT][RT];
  for (int t = 0; t < NT; t++)
    for (int r = 0; r < RT; r++) P[t][r] = simdgroup_matrix<float, 8, 8>(0.0f);
  for (int k0 = sg * 32; k0 < K; k0 += 32 * SGS) {
    const int blk = k0 / B::QK, e0 = k0 % B::QK;
    float w[NT][8];
    for (int t = 0; t < NT; t++) B::quad(wr[t] + size_t(blk) * B::BYTES, e0, fn, w[t]);
    for (int i = 0; i < 4; i++) {
      simdgroup_matrix<float, 8, 8> bx[RT];
      for (int r = 0; r < RT; r++) {
        bx[r].thread_elements()[0] = float(xr[r][0][k0 + 8 * i + fm]);
        bx[r].thread_elements()[1] = float(xr[r][1][k0 + 8 * i + fm]);
      }
      for (int t = 0; t < NT; t++) {
        simdgroup_matrix<float, 8, 8> aw;
        aw.thread_elements()[0] = w[t][2 * i];
        aw.thread_elements()[1] = w[t][2 * i + 1];
        for (int r = 0; r < RT; r++) simdgroup_multiply_accumulate(P[t][r], aw, bx[r], P[t][r]);
      }
    }
  }
  threadgroup float red[8 * NT * RT * 64]; // window_sgs simdgroups at most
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


// Windows of a Q4_K or Q6_K matrix: as tf_gg_mw, with K inside each 8 x 8 tile reordered so a lane's weights are its
// own 8 contiguous bytes (tile i's column c is byte 8 (c / 2) + 2 i + c % 2 of the 32-byte run), read in one load and
// decoded four to a word; the input rows take the same order.
template <typename B> struct tf_gg_wk;
template <> struct tf_gg_wk<tf_gg_q4_k> {
  // weights 32 j .. 32 j + 31 of block b, the lane's bytes 4 fn .. 4 fn + 7 of their run, in w[0..7]
  static inline void run(const device uchar* b, int j, int fn, thread float* w) {
    const uchar2 sm = tf_gg_sm(b + 4, j);
    const float d = tf_gg_half(b) * float(sm.x), m = tf_gg_half(b + 2) * float(sm.y);
    const uint2 q = *(const device uint2*)(b + 16 + 32 * (j / 2) + 4 * fn);
    const uint sh = 4 * (j % 2);
    const float4 lo = fma(float4(as_type<uchar4>((q.x >> sh) & 0x0F0F0F0Fu)), d, -m);
    const float4 hi = fma(float4(as_type<uchar4>((q.y >> sh) & 0x0F0F0F0Fu)), d, -m);
    for (int e = 0; e < 4; e++) { w[e] = lo[e]; w[4 + e] = hi[e]; }
  }
};
template <> struct tf_gg_wk<tf_gg_q6_k> {
  static inline void run(const device uchar* b, int j, int fn, thread float* w) {
    const int n = j / 4, g = j % 4;
    // 210-byte blocks are only 2-byte aligned
    const ushort4 l4 = ushort4(*(const device packed_ushort4*)(b + n * 64 + (g & 1) * 32 + 4 * fn));
    const ushort4 h4 = ushort4(*(const device packed_ushort4*)(b + 128 + n * 32 + 4 * fn));
    const uint2 ql = uint2(uint(l4.x) | (uint(l4.y) << 16), uint(l4.z) | (uint(l4.w) << 16));
    const uint2 qh = uint2(uint(h4.x) | (uint(h4.y) << 16), uint(h4.z) | (uint(h4.w) << 16));
    const float d = tf_gg_half(b + 208) * float(((const device char*)(b + 192))[n * 8 + fn / 4 + 2 * g]);
    const uint sl = 4 * (g >> 1), shh = 2 * g;
    const uint v0 = ((ql.x >> sl) & 0x0F0F0F0Fu) | (((qh.x >> shh) & 0x03030303u) << 4);
    const uint v1 = ((ql.y >> sl) & 0x0F0F0F0Fu) | (((qh.y >> shh) & 0x03030303u) << 4);
    const float4 lo = fma(float4(as_type<uchar4>(v0)), d, -32.0f * d);
    const float4 hi = fma(float4(as_type<uchar4>(v1)), d, -32.0f * d);
    for (int e = 0; e < 4; e++) { w[e] = lo[e]; w[4 + e] = hi[e]; }
  }
};
template <typename B, int NT, int RT>
[[kernel]] void tf_gg_mwk(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                          constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                          uint sgi [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int K = a.K, N = a.N, R = a.R, SGS = int(sgs), sg = int(sgi);
  const size_t rowbytes = size_t(K / 256) * B::BYTES;
  const int qid = int(lane) / 4;
  const int fm = (qid & 4) + ((int(lane) / 2) % 4);
  const int fn = (qid & 2) * 2 + (int(lane) % 2) * 2;
  const int n0 = int(tg.x) * 8 * NT, x0 = int(tg.y) * 8 * RT;
  const device uchar* wr[NT];
  for (int t = 0; t < NT; t++) wr[t] = tf_gg_row(W, a, min(n0 + 8 * t + fm, N - 1), rowbytes);
  const device bfloat* xr[RT][2];
  for (int r = 0; r < RT; r++)
    for (int h = 0; h < 2; h++) xr[r][h] = X + size_t(min(x0 + 8 * r + fn + h, R - 1)) * K + 8 * (fm >> 1) + (fm & 1);
  simdgroup_matrix<float, 8, 8> P[NT][RT];
  for (int t = 0; t < NT; t++)
    for (int r = 0; r < RT; r++) P[t][r] = simdgroup_matrix<float, 8, 8>(0.0f);
  for (int k0 = sg * 32; k0 < K; k0 += 32 * SGS) {
    const int blk = k0 / 256, j = (k0 % 256) / 32;
    float w[NT][8];
    for (int t = 0; t < NT; t++) tf_gg_wk<B>::run(wr[t] + size_t(blk) * B::BYTES, j, fn, w[t]);
    for (int i = 0; i < 4; i++) {
      simdgroup_matrix<float, 8, 8> bx[RT];
      for (int r = 0; r < RT; r++) {
        bx[r].thread_elements()[0] = float(xr[r][0][k0 + 2 * i]);
        bx[r].thread_elements()[1] = float(xr[r][1][k0 + 2 * i]);
      }
      for (int t = 0; t < NT; t++) {
        simdgroup_matrix<float, 8, 8> aw;
        aw.thread_elements()[0] = w[t][2 * i];
        aw.thread_elements()[1] = w[t][2 * i + 1];
        for (int r = 0; r < RT; r++) simdgroup_multiply_accumulate(P[t][r], aw, bx[r], P[t][r]);
      }
    }
  }
  threadgroup float red[8 * NT * RT * 64];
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
#define TF_GG_MWK(T, NT, RT) template [[host_name("tf_gg_mwk_" #T "_" #NT "_" #RT)]] [[kernel]] void \
  tf_gg_mwk<tf_gg_##T, NT, RT>(const device bfloat*, const device uchar*, constant TfGgArgs&, device bfloat*, uint, uint, \
  uint, uint2);
TF_GG_MWK(q4_k, 4, 1)
TF_GG_MWK(q4_k, 4, 2)
TF_GG_MWK(q6_k, 4, 1)
TF_GG_MWK(q6_k, 4, 2)

// One input row of a Q4_K matrix: 8 lanes a block on the two 16-byte runs (chunks iq and iq + 2, bytes 8ir..8ir+7)
// of sub-blocks 2iq, 2iq + 1, 2iq + 4 and 2iq + 5; NR rows a simdgroup share the inputs held in registers. Nibbles are
// masked in place (no shifts): the 16-bit word's products carry 1, 16, 256 or 4096, taken out with exact powers of two.
template <int NR>
[[kernel]] void tf_gg_mv1_q4_k(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                               constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                               uint sgi [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int K = a.K, N = a.N;
  const int nb = K / 256;
  const size_t rowbytes = size_t(nb) * 144;
  const int first = (int(tg.x) * int(sgs) + int(sgi)) * NR;
  if (first >= N) return;
  const int ix = int(lane) / 8, it = int(lane) % 8, iq = it / 4, ir = it % 4;
  const device bfloat* y4 = X + size_t(tg.y) * K + ix * 256 + 64 * iq + 8 * ir;
  float sumf[NR];
  for (int r = 0; r < NR; r++) sumf[r] = 0.0f;
  for (int ib = ix; ib < nb; ib += 4) {
    float yl[16], yh[16];
    tf_gg_x8(y4, yl);
    tf_gg_x8(y4 + 32, yl + 8);
    tf_gg_x8(y4 + 128, yh);
    tf_gg_x8(y4 + 160, yh + 8);
    float4 sumy = 0.0f;
    for (int i = 0; i < 8; i++) {
      sumy[0] += yl[i];
      sumy[1] += yl[i + 8];
      sumy[2] += yh[i];
      sumy[3] += yh[i + 8];
    }
    for (int r = 0; r < NR; r++) {
      const device uchar* b = tf_gg_row(W, a, min(first + r, N - 1), rowbytes) + size_t(ib) * 144;
      const device ushort* sc = (const device ushort*)(b + 4) + iq;
      const uint s0 = sc[0], s2 = sc[2], s4 = sc[4];
      const uint scl = s0 & 0x3F3Fu, mnl = s2 & 0x3F3Fu;
      const uint sch = (s4 & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2), mnh = ((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2);
      const device ushort* q1 = (const device ushort*)(b + 16) + 16 * iq + 4 * ir;
      const device ushort* q2 = q1 + 32;
      float4 acc1 = 0.0f, acc2 = 0.0f;
      for (int i = 0; i < 4; i++) {
        const uint v1 = q1[i], v2 = q2[i];
        acc1[0] = fma(yl[2 * i], float(v1 & 0x000Fu), acc1[0]);
        acc1[1] = fma(yl[2 * i + 1], float(v1 & 0x0F00u), acc1[1]);
        acc1[2] = fma(yl[2 * i + 8], float(v1 & 0x00F0u), acc1[2]);
        acc1[3] = fma(yl[2 * i + 9], float(v1 & 0xF000u), acc1[3]);
        acc2[0] = fma(yh[2 * i], float(v2 & 0x000Fu), acc2[0]);
        acc2[1] = fma(yh[2 * i + 1], float(v2 & 0x0F00u), acc2[1]);
        acc2[2] = fma(yh[2 * i + 8], float(v2 & 0x00F0u), acc2[2]);
        acc2[3] = fma(yh[2 * i + 9], float(v2 & 0xF000u), acc2[3]);
      }
      const float d = tf_gg_half(b), dmin = tf_gg_half(b + 2);
      const float s = (acc1[0] + acc1[1] * (1.0f / 256.0f)) * float(scl & 0xFF) +
                      (acc1[2] + acc1[3] * (1.0f / 256.0f)) * float(scl >> 8) * (1.0f / 16.0f) +
                      (acc2[0] + acc2[1] * (1.0f / 256.0f)) * float(sch & 0xFF) +
                      (acc2[2] + acc2[3] * (1.0f / 256.0f)) * float(sch >> 8) * (1.0f / 16.0f);
      const float m = sumy[0] * float(mnl & 0xFF) + sumy[1] * float(mnl >> 8) + sumy[2] * float(mnh & 0xFF) + sumy[3] * float(mnh >> 8);
      sumf[r] += d * s - dmin * m;
    }
    y4 += 4 * 256;
  }
  for (int r = 0; r < NR; r++) {
    const float v = simd_sum(sumf[r]);
    if (lane == 0 && first + r < N) OUT[size_t(tg.y) * a.LD + first + r] = bfloat(v);
  }
}
template [[host_name("tf_gg_mv1_q4_k_2")]] [[kernel]] void tf_gg_mv1_q4_k<2>(const device bfloat*, const device uchar*,
  constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);
template [[host_name("tf_gg_mv1_q4_k_4")]] [[kernel]] void tf_gg_mv1_q4_k<4>(const device bfloat*, const device uchar*,
  constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);

// A prompt chunk on blocked tiles: 64 W rows by 32 input rows a threadgroup of 4 simdgroups, K in steps of 32. The
// threadgroup tiles are stored as whole 8 x 8 blocks (W transposed, k by n; inputs n by k), so every matrix load is
// 64 contiguous halves; each simdgroup owns 32 W rows by 16 input rows in eight 8 x 8 sums.
template <typename B, int M>
[[kernel]] void tf_gg_mmb(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                          constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                          device float* PART [[buffer(4)]],
                          uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  // M input rows a threadgroup (32 or 64); each simdgroup owns 32 W rows by M / 2 input rows
  constexpr int MB = M / 8, SR = M / 16;
  threadgroup float shm[64 * M]; // the two tiles (2048 + 32 M halves) while K runs, then the M x 64 results
  threadgroup half* sa = (threadgroup half*)shm;
  threadgroup half* sb = sa + 2048;
  const int K = a.K, N = a.N, R = a.R;
  const size_t rowbytes = size_t(K / B::QK) * B::BYTES;
  const int n0 = int(tg.x) * 64, m0 = int(tg.y) * M;
  const int sg = int(sgi);
  const int wn = int(tid) / 2, wk = int(tid) % 2;
  const device uchar* wrow = tf_gg_row(W, a, min(n0 + wn, N - 1), rowbytes);
  simdgroup_matrix<float, 8, 8> mc[4 * SR];
  for (int i = 0; i < 4 * SR; i++) mc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
  const int kc = ((K / 32 + a.KS - 1) / a.KS) * 32;
  const int kbeg = int(tg.z) * kc, kend = min(K, kbeg + kc);
  for (int k0 = kbeg; k0 < kend; k0 += 32) {
    float v[16];
    const int e = k0 + 16 * wk;
    B::run16(wrow + size_t(e / B::QK) * B::BYTES, (e % B::QK) / 16, v);
    float xv[M / 32][8];
    for (int h = 0; h < M / 32; h++) {
      const int xr = int(tid) / 4 + 32 * h, xk = int(tid) % 4;
      tf_gg_x8(X + size_t(min(m0 + xr, R - 1)) * K + k0 + 8 * xk, xv[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 16; i++) {
      const int kb = 2 * wk + i / 8, rb = wn / 8;
      sa[64 * (8 * kb + rb) + 8 * (i % 8) + (wn % 8)] = half(v[i]);
    }
    for (int h = 0; h < M / 32; h++) {
      const int xr = int(tid) / 4 + 32 * h, xk = int(tid) % 4;
      threadgroup half* d = sb + 64 * (MB * xk + xr / 8) + 8 * (xr % 8);
      *(threadgroup half4*)d = half4(xv[h][0], xv[h][1], xv[h][2], xv[h][3]);
      *(threadgroup half4*)(d + 4) = half4(xv[h][4], xv[h][5], xv[h][6], xv[h][7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half* la = sa + 4 * 64 * (sg % 2);
    const threadgroup half* lb = sb + SR * 64 * (sg / 2);
    for (int ik = 0; ik < 4; ik++) {
      simdgroup_matrix<half, 8, 8> ma[4], mb[SR];
      for (int i = 0; i < 4; i++) simdgroup_load(ma[i], la + 64 * i, 8);
      for (int i = 0; i < SR; i++) simdgroup_load(mb[i], lb + 64 * i, 8);
      for (int i = 0; i < 4 * SR; i++) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
      la += 8 * 64;
      lb += MB * 64;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* c = shm + (8 * SR * (sg / 2)) * 64 + 32 * (sg % 2);
  for (int i = 0; i < 4 * SR; i++) simdgroup_store(mc[i], c + 8 * (i % 4) + 8 * 64 * (i / 4), 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < M * 64; idx += 128) {
    const int r = idx / 64, n = idx % 64;
    if (m0 + r >= R || n0 + n >= N) continue;
    if (a.KS == 1) OUT[size_t(m0 + r) * a.LD + n0 + n] = bfloat(shm[idx]);
    else PART[(size_t(tg.z) * R + m0 + r) * N + n0 + n] = shm[idx];
  }
}

// The K parts' sums of a split prompt tile added up into the bf16 output.
[[kernel]] void tf_gg_reduce(constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                             const device float* PART [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
  if (int(p.x) >= a.N || int(p.y) >= a.R) return;
  float v = 0.0f;
  for (int z = 0; z < a.KS; z++) v += PART[(size_t(z) * a.R + p.y) * a.N + p.x];
  OUT[size_t(p.y) * a.LD + p.x] = bfloat(v);
}

// 2 to 4 input rows of a Q4_K matrix: each lane keeps its two 16-byte runs and scales of NR W rows in registers for a
// block, then streams every input row through them (masked nibbles, power-of-two corrections): weights read once.
template <int NR, int RR>
[[kernel]] void tf_gg_mvr_q4_k(const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                               constant TfGgArgs& a [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
                               uint sgi [[simdgroup_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const int K = a.K, N = a.N, R = a.R;
  const int nb = K / 256;
  const size_t rowbytes = size_t(nb) * 144;
  const int first = (int(tg.x) * int(sgs) + int(sgi)) * NR;
  if (first >= N) return;
  const int x0 = int(tg.y) * RR;
  const int ix = int(lane) / 8, it = int(lane) % 8, iq = it / 4, ir = it % 4;
  const device uchar* rows[NR];
  for (int n = 0; n < NR; n++) rows[n] = tf_gg_row(W, a, min(first + n, N - 1), rowbytes);
  const device bfloat* xs[RR];
  for (int r = 0; r < RR; r++) xs[r] = X + size_t(min(x0 + r, R - 1)) * K + 64 * iq + 8 * ir;
  float sumf[RR][NR];
  for (int r = 0; r < RR; r++)
    for (int n = 0; n < NR; n++) sumf[r][n] = 0.0f;
  for (int ib = ix; ib < nb; ib += 4) {
    ushort4 q1[NR], q2[NR];
    float scl[NR][4], mnf[NR][4], dd[NR], dm[NR];
    for (int n = 0; n < NR; n++) {
      const device uchar* b = rows[n] + size_t(ib) * 144;
      const device ushort* sc = (const device ushort*)(b + 4) + iq;
      const uint s0 = sc[0], s2 = sc[2], s4 = sc[4];
      const uint sl = s0 & 0x3F3Fu, ml = s2 & 0x3F3Fu;
      const uint sh = (s4 & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2), mh = ((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2);
      scl[n][0] = float(sl & 0xFF);
      scl[n][1] = float(sl >> 8) * (1.0f / 16.0f);
      scl[n][2] = float(sh & 0xFF);
      scl[n][3] = float(sh >> 8) * (1.0f / 16.0f);
      mnf[n][0] = float(ml & 0xFF);
      mnf[n][1] = float(ml >> 8);
      mnf[n][2] = float(mh & 0xFF);
      mnf[n][3] = float(mh >> 8);
      const device ushort4* qp = (const device ushort4*)((const device ushort*)(b + 16) + 16 * iq + 4 * ir);
      q1[n] = qp[0];
      q2[n] = qp[8];
      dd[n] = tf_gg_half(b);
      dm[n] = tf_gg_half(b + 2);
    }
    for (int r = 0; r < RR; r++) {
      const device bfloat* y4 = xs[r] + ib * 256;
      float yl[16], yh[16];
      tf_gg_x8(y4, yl);
      tf_gg_x8(y4 + 32, yl + 8);
      tf_gg_x8(y4 + 128, yh);
      tf_gg_x8(y4 + 160, yh + 8);
      float4 sumy = 0.0f;
      for (int i = 0; i < 8; i++) {
        sumy[0] += yl[i];
        sumy[1] += yl[i + 8];
        sumy[2] += yh[i];
        sumy[3] += yh[i + 8];
      }
      for (int n = 0; n < NR; n++) {
        float4 acc1 = 0.0f, acc2 = 0.0f;
        for (int i = 0; i < 4; i++) {
          const uint v1 = q1[n][i], v2 = q2[n][i];
          acc1[0] = fma(yl[2 * i], float(v1 & 0x000Fu), acc1[0]);
          acc1[1] = fma(yl[2 * i + 1], float(v1 & 0x0F00u), acc1[1]);
          acc1[2] = fma(yl[2 * i + 8], float(v1 & 0x00F0u), acc1[2]);
          acc1[3] = fma(yl[2 * i + 9], float(v1 & 0xF000u), acc1[3]);
          acc2[0] = fma(yh[2 * i], float(v2 & 0x000Fu), acc2[0]);
          acc2[1] = fma(yh[2 * i + 1], float(v2 & 0x0F00u), acc2[1]);
          acc2[2] = fma(yh[2 * i + 8], float(v2 & 0x00F0u), acc2[2]);
          acc2[3] = fma(yh[2 * i + 9], float(v2 & 0xF000u), acc2[3]);
        }
        const float sm = (acc1[0] + acc1[1] * (1.0f / 256.0f)) * scl[n][0] + (acc1[2] + acc1[3] * (1.0f / 256.0f)) * scl[n][1] +
                         (acc2[0] + acc2[1] * (1.0f / 256.0f)) * scl[n][2] + (acc2[2] + acc2[3] * (1.0f / 256.0f)) * scl[n][3];
        const float mn = sumy[0] * mnf[n][0] + sumy[1] * mnf[n][1] + sumy[2] * mnf[n][2] + sumy[3] * mnf[n][3];
        sumf[r][n] += dd[n] * sm - dm[n] * mn;
      }
    }
  }
  for (int r = 0; r < RR; r++)
    for (int n = 0; n < NR; n++) {
      const float v = simd_sum(sumf[r][n]);
      if (lane == 0 && x0 + r < R && first + n < N) OUT[size_t(x0 + r) * a.LD + first + n] = bfloat(v);
    }
}
template [[host_name("tf_gg_mvr_q4_k_2_2")]] [[kernel]] void tf_gg_mvr_q4_k<2, 2>(const device bfloat*, const device uchar*,
  constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);
template [[host_name("tf_gg_mvr_q4_k_2_4")]] [[kernel]] void tf_gg_mvr_q4_k<2, 4>(const device bfloat*, const device uchar*,
  constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);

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
  const device bfloat*, const device uchar*, constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);
#define TF_GG_MW(T, NT, RT) template [[host_name("tf_gg_mw_" #T "_" #NT "_" #RT)]] [[kernel]] void tf_gg_mw<tf_gg_##T, NT, RT>( \
  const device bfloat*, const device uchar*, constant TfGgArgs&, device bfloat*, uint, uint, uint, uint2);
#define TF_GG_TYPE(T) TF_GG_MV(T, 1) TF_GG_MV(T, 2) TF_GG_MV(T, 4) TF_GG_MV(T, 8) \
  TF_GG_MW(T, 1, 1) TF_GG_MW(T, 2, 1) TF_GG_MW(T, 4, 1) TF_GG_MW(T, 1, 2) TF_GG_MW(T, 2, 2) TF_GG_MW(T, 4, 2) \
  template [[host_name("tf_gg_mmb_" #T "_64")]] [[kernel]] void tf_gg_mmb<tf_gg_##T, 64>(const device bfloat*, \
    const device uchar*, constant TfGgArgs&, device bfloat*, device float*, uint, uint, uint3); \
  template [[host_name("tf_gg_mmb_" #T "_32")]] [[kernel]] void tf_gg_mmb<tf_gg_##T, 32>(const device bfloat*, \
    const device uchar*, constant TfGgArgs&, device bfloat*, device float*, uint, uint, uint3); \
  template [[host_name("tf_gg_embed_" #T)]] [[kernel]] void tf_gg_embed<tf_gg_##T>(const device uint*, \
    const device uchar*, constant TfGgEmbedArgs&, device bfloat*, uint2);
TF_GG_TYPE(q4_0)
TF_GG_TYPE(q8_0)
TF_GG_TYPE(q4_k)
TF_GG_TYPE(q6_k)
