// SVE vector-length-agnostic loops: the same binary is correct for any hardware vector length (128-bit Graviton4, 256-bit Graviton3, ...).
// Build: aarch64-linux-gnu-gcc -O2 -march=armv8.2-a+sve arm_sve_vla.c -o sve_vla      (native: -mcpu=native on an SVE machine)
#include <arm_sve.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

static void saxpy(float a, const float* x, float* y, int64_t n) {
  for (int64_t i = 0; i < n; i += svcntw()) {                  // svcntw() = number of 32-bit lanes in this machine's vector
    svbool_t pg = svwhilelt_b32(i, n);                         // predicate masks the tail: no scalar epilogue needed
    svfloat32_t vx = svld1(pg, x + i), vy = svld1(pg, y + i);
    svst1(pg, y + i, svmla_n_f32_x(pg, vy, vx, a));
  }
}

static float dot(const float* x, const float* y, int64_t n) {
  svfloat32_t acc = svdup_f32(0.0f);
  for (int64_t i = 0; i < n; i += svcntw()) {
    svbool_t pg = svwhilelt_b32(i, n);
    acc = svmla_f32_m(pg, acc, svld1(pg, x + i), svld1(pg, y + i));   // _m keeps inactive lanes of acc untouched
  }
  return svaddv_f32(svptrue_b32(), acc);                       // the reduction order depends on the vector length: results may differ in the last bits
}

int main() {
  enum { N = 1003 };                                            // deliberately not a multiple of any vector length
  float x[N], y[N], r[N];
  for (int i = 0; i < N; ++i) { x[i] = (float)(i % 17) - 8.0f; y[i] = (float)(i % 5) * 0.5f; r[i] = y[i] + 2.5f * x[i]; }
  float d_ref = 0; for (int i = 0; i < N; ++i) d_ref += x[i] * y[i];
  float d = dot(x, y, N);
  saxpy(2.5f, x, y, N);
  double maxerr = 0; for (int i = 0; i < N; ++i) maxerr = fmax(maxerr, fabs(y[i] - r[i]));
  printf("vector length: %d bits (%d fp32 lanes) | saxpy max|err|=%g | dot=%g ref=%g  %s\n", (int)svcntw() * 32, (int)svcntw(), maxerr, d, d_ref,
         (maxerr == 0 && fabsf(d - d_ref) < 1e-2f) ? "OK" : "FAIL");
  return !(maxerr == 0 && fabsf(d - d_ref) < 1e-2f);
}
