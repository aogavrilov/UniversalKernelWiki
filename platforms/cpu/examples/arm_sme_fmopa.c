// Arm SME (Apple M4/M5 and other Armv9.2 SME cores): FP32 outer-product accumulate into a ZA tile with FMOPA, written as inline assembly.
// C[SVL/32 x SVL/32] = sum over k of outer(a_k, b_k).  On Apple M4 the streaming vector length is 512 bits -> a 16x16 fp32 tile, 256 FMA per instruction.
// Build (cross):  clang --target=aarch64-linux-gnu -march=armv9-a+sme -O2 -isystem /usr/aarch64-linux-gnu/include -c arm_sme_fmopa.c
//                 aarch64-linux-gnu-gcc -static arm_sme_fmopa.o -o sme_fmopa
// Native macOS (M4+):  clang -O2 -mcpu=apple-m4 arm_sme_fmopa.c -o sme_fmopa   (Apple's assembler accepts smstart / fmopa; availability: sysctl hw.optional.arm.FEAT_SME)
// Note: smstart/smstop zero the vector registers and the callee-saved d8-d15, so the clobber list below names them. Production code should use
// the ACLE (__arm_streaming, __arm_new("za")) or a library (Accelerate, KleidiAI) -- see tech-arm-sme-streaming-mode.
#include <stdint.h>
#include <stdio.h>
#include <math.h>

static long svl_bytes(void) { long v; __asm__ volatile("rdsvl %0, #1" : "=r"(v)); return v; }

static void sme_outer(const float* a, const float* b, float* c, long K) {
  __asm__ volatile(
      "rdsvl x9, #1\n"                     // streaming vector length in bytes
      "smstart\n"                          // PSTATE.SM=1 and PSTATE.ZA=1
      "ptrue p0.s\n"
      "zero {za}\n"
      "mov x10, %[a]\n"
      "mov x11, %[b]\n"
      "mov x12, %[K]\n"
      "1:\n"
      "ld1w {z0.s}, p0/z, [x10]\n"
      "ld1w {z1.s}, p0/z, [x11]\n"
      "fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"   // ZA0[i][j] += a[i] * b[j]
      "add x10, x10, x9\n"
      "add x11, x11, x9\n"
      "subs x12, x12, #1\n"
      "b.ne 1b\n"
      "lsr x13, x9, #2\n"                  // rows in the fp32 tile
      "mov w12, #0\n"
      "mov x14, %[c]\n"
      "2:\n"
      "st1w {za0h.s[w12, 0]}, p0, [x14]\n" // store horizontal slice (row) w12
      "add x14, x14, x9\n"
      "add w12, w12, #1\n"
      "cmp x12, x13\n"
      "b.lo 2b\n"
      "smstop\n"
      :
      : [a] "r"(a), [b] "r"(b), [c] "r"(c), [K] "r"(K)
      : "x9", "x10", "x11", "x12", "x13", "x14", "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
        "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

int main(void) {
  long vl = svl_bytes() / 4;               // fp32 lanes per streaming vector
  enum { K = 40, MAXVL = 64 };
  static float a[K * MAXVL], b[K * MAXVL], c[MAXVL * MAXVL], r[MAXVL * MAXVL];
  for (long k = 0; k < K; ++k) for (long i = 0; i < vl; ++i) { a[k * vl + i] = (float)((k + i) % 7) - 3.0f; b[k * vl + i] = (float)((k * 3 + i) % 5) * 0.5f; }
  for (long i = 0; i < vl; ++i) for (long j = 0; j < vl; ++j) { float s = 0; for (long k = 0; k < K; ++k) s += a[k * vl + i] * b[k * vl + j]; r[i * vl + j] = s; }
  sme_outer(a, b, c, K);
  double maxerr = 0; for (long i = 0; i < vl * vl; ++i) maxerr = fmax(maxerr, fabs(c[i] - r[i]));
  printf("SVL = %ld bits -> %ldx%ld fp32 tile | max|err| = %g  %s\n", vl * 32, vl, vl, maxerr, maxerr < 1e-3 ? "OK" : "FAIL");
  return maxerr >= 1e-3;
}
