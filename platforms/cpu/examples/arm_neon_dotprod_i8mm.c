// AArch64 NEON integer dot products: SDOT (dotprod, Armv8.2) and SMMLA (i8mm, Armv8.6 / Apple M2+ / Graviton3+ / Oryon).
// Build: aarch64-linux-gnu-gcc -O2 -march=armv8.6-a+dotprod+i8mm arm_neon_dotprod_i8mm.c -o neon_dot      (native Arm: gcc/clang -mcpu=native)
#include <arm_neon.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// s8 . s8 -> s32 : each vdotq_s32 does 16 MACs (4 per 32-bit lane)
static int32_t dot_sdot(const int8_t* a, const int8_t* b, int n) {          // n % 16 == 0
  int32x4_t acc = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 16) acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
  return vaddvq_s32(acc);
}

// 2x2 output tile: C[i][j] += sum_k A[i][k] * B[j][k]  (B stored as rows = output columns), 8 k per instruction. One vmmlaq = 32 MACs.
static void tile2x2_smmla(const int8_t* A /*2 x K, row-major*/, const int8_t* Bt /*2 x K, row-major (B transposed)*/, int K, int32_t C[4]) {
  int32x4_t acc = vdupq_n_s32(0);                                             // lanes: C00 C01 C10 C11
  for (int k = 0; k < K; k += 8) {
    int8x16_t a = vcombine_s8(vld1_s8(A + k), vld1_s8(A + K + k));            // [row0[k..k+8], row1[k..k+8]]
    int8x16_t b = vcombine_s8(vld1_s8(Bt + k), vld1_s8(Bt + K + k));
    acc = vmmlaq_s32(acc, a, b);
  }
  vst1q_s32(C, acc);
}

int main() {
  enum { N = 1024, K = 256 };
  int8_t a[N], b[N]; int bad = 0;
  for (int i = 0; i < N; ++i) { a[i] = (int8_t)(rand() % 255 - 127); b[i] = (int8_t)(rand() % 255 - 127); }
  int32_t ref = 0; for (int i = 0; i < N; ++i) ref += (int)a[i] * (int)b[i];
  int32_t v = dot_sdot(a, b, N); bad += v != ref;
  printf("sdot   : %d vs ref %d  %s\n", v, ref, v == ref ? "OK" : "FAIL");
  int8_t A[2 * K], Bt[2 * K]; int32_t C[4], R[4] = {0, 0, 0, 0};
  for (int i = 0; i < 2 * K; ++i) { A[i] = (int8_t)(rand() % 255 - 127); Bt[i] = (int8_t)(rand() % 255 - 127); }
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) for (int k = 0; k < K; ++k) R[i * 2 + j] += (int)A[i * K + k] * (int)Bt[j * K + k];
  tile2x2_smmla(A, Bt, K, C);
  int ok = 1; for (int i = 0; i < 4; ++i) ok &= C[i] == R[i];
  printf("smmla  : [%d %d %d %d] vs ref [%d %d %d %d]  %s\n", C[0], C[1], C[2], C[3], R[0], R[1], R[2], R[3], ok ? "OK" : "FAIL");
  return bad || !ok;
}
