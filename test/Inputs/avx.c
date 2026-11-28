// AVX2 / FMA functions for kraftwerk-difftest --reference=host (Unicorn
// does not execute VEX code). Built with -O2 -mavx2 -mfma; see
// test/Lift/avx.test.

#include <immintrin.h>

// vpcmpeqb ymm, vpmovmskb, popcnt; scalar tail.
int count_eq(const char *p, int n, char c) {
  __m256i k = _mm256_set1_epi8(c);
  int count = 0, i = 0;
  for (; i + 32 <= n; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i *)(p + i));
    count += __builtin_popcount(
        (unsigned)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, k)));
  }
  for (; i < n; ++i)
    count += p[i] == c;
  return count;
}

// Auto-vectorized FMA reduction (vfmadd231pd ymm, vextractf128, ...).
double dot(const double *a, const double *b, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i)
    s += a[i] * b[i];
  return s;
}

// y = a * x + y in place, 8 lanes at a time.
void saxpy(float *y, const float *x, float a, int n) {
  for (int i = 0; i < n; ++i)
    y[i] = a * x[i] + y[i];
}

// Horizontal maximum: vpmaxsd ymm, vextracti128, vpshufd.
int max_of(const int *p, int n) {
  int m = -2147483647 - 1;
  for (int i = 0; i < n; ++i)
    m = p[i] > m ? p[i] : m;
  return m;
}

// Cross-lane permutes and blends.
void shuffle(int *out, const int *a, const int *b) {
  __m256i x = _mm256_loadu_si256((const __m256i *)a);
  __m256i y = _mm256_loadu_si256((const __m256i *)b);
  __m256i idx = _mm256_setr_epi32(7, 0, 5, 2, 3, 6, 1, 4);
  __m256i p = _mm256_permutevar8x32_epi32(x, idx);       // vpermd
  __m256i q = _mm256_permute4x64_epi64(y, 0x4E);         // vpermq
  __m256i r = _mm256_permute2x128_si256(p, q, 0x21);     // vperm2i128
  __m256i s = _mm256_blendv_epi8(p, q, x);               // vpblendvb
  __m256i t = _mm256_blend_epi32(r, s, 0xA5);            // vpblendd
  __m256i u = _mm256_shuffle_epi8(t, y);                 // vpshufb
  __m256i v = _mm256_unpacklo_epi16(u, x);               // vpunpcklwd
  __m128i hi = _mm256_extracti128_si256(v, 1);           // vextracti128
  __m256i w = _mm256_inserti128_si256(v, _mm_add_epi32(hi, hi), 0);
  _mm256_storeu_si256((__m256i *)out, w);
  _mm256_storeu_si256((__m256i *)out + 1, _mm256_broadcastd_epi32(hi));
}

// Per-lane shifts and sign extension.
void shifts(long long *out, const unsigned *a, const unsigned *b) {
  __m256i x = _mm256_loadu_si256((const __m256i *)a);
  __m256i c = _mm256_and_si256(_mm256_loadu_si256((const __m256i *)b),
                               _mm256_set1_epi32(63));
  __m256i l = _mm256_sllv_epi32(x, c);
  __m256i r = _mm256_srlv_epi32(x, c);
  __m256i s = _mm256_srav_epi32(x, c);
  __m256i m = _mm256_xor_si256(_mm256_xor_si256(l, r), s);
  _mm256_storeu_si256((__m256i *)out,
                      _mm256_cvtepi32_epi64(_mm256_castsi256_si128(m)));
  _mm256_storeu_si256((__m256i *)out + 1,
                      _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m, 1)));
}

// Masked load and store of the first k lanes (vpmaskmovd).
void masked_copy(int *out, const int *in, int k) {
  __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(k & 7), lane);
  __m256i v = _mm256_maskload_epi32(in, mask);
  _mm256_maskstore_epi32(out, mask, _mm256_add_epi32(v, v));
}

// Integer to double (vcvtdq2pd ymm) and a fused multiply-subtract.
double convert(const int *p, double k) {
  __m256d d = _mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i *)p));
  __m256d f = _mm256_fmsub_pd(d, _mm256_set1_pd(k), d);
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(f),
                         _mm256_extractf128_pd(f, 1));
  return _mm_cvtsd_f64(_mm_hadd_pd(s, s));
}
