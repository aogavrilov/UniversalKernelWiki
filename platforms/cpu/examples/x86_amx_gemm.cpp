// Intel AMX (Sapphire Rapids / Emerald Rapids / Granite Rapids): bf16 32x32 tile GEMM and one int8 tile product, with correctness checks.
// Build: g++ -O2 -mamx-tile -mamx-bf16 -mamx-int8 x86_amx_gemm.cpp -o amx_gemm        (Linux kernel >= 5.16: needs the permission syscall below)
// Layouts: A tile = 16 rows x 32 bf16 (row-major); B tile must be in "VNNI" layout: Bv[k/2][n][2]; C tile = 16 x 16 fp32.
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct alignas(64) TileCfg { uint8_t palette_id, start_row, reserved[14]; uint16_t colsb[16]; uint8_t rows[16]; };

static bool amx_enable(int rows_per_tile = 16, int colsb = 64) {
  if (syscall(SYS_arch_prctl, 0x1023 /*ARCH_REQ_XCOMP_PERM*/, 18 /*XFEATURE_XTILEDATA*/) != 0) return false;
  TileCfg cfg; std::memset(&cfg, 0, sizeof cfg);
  cfg.palette_id = 1;
  for (int t = 0; t < 8; ++t) { cfg.rows[t] = (uint8_t)rows_per_tile; cfg.colsb[t] = (uint16_t)colsb; }
  _tile_loadconfig(&cfg);
  return true;
}

static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }   // round-to-nearest-even
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

// C[32x32] += A[32xK] * B[Kx32]; A row-major bf16 (lda = K), Bv packed as [k/2][n][2] for all 32 columns; C fp32 row-major (ldc = 32). K % 32 == 0.
__attribute__((noinline)) static void gemm32x32_bf16(int K, const uint16_t* A, const uint16_t* Bv0, const uint16_t* Bv1, float* C) {
  _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);               // tmm0..3 = four 16x16 C tiles
  for (int k = 0; k < K; k += 32) {
    _tile_loadd(4, A + k, K * 2);                                           // A rows 0..15
    _tile_loadd(5, A + (size_t)16 * K + k, K * 2);                          // A rows 16..31
    _tile_loadd(6, Bv0 + (size_t)(k / 2) * 32, 64);                         // B cols 0..15 (VNNI)
    _tile_loadd(7, Bv1 + (size_t)(k / 2) * 32, 64);                         // B cols 16..31
    _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7);
    _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
  }
  _tile_stored(0, C, 128);                       _tile_stored(1, C + 16, 128);                   // ldc = 32 floats = 128 bytes
  _tile_stored(2, C + 16 * 32, 128);             _tile_stored(3, C + 16 * 32 + 16, 128);
}

int main() {
  if (!amx_enable()) { std::puts("AMX not available (no CPU support, old kernel, or permission denied)"); return 2; }
  const int K = 512;
  std::vector<float> Af(32 * K), Bf((size_t)K * 32);
  for (auto& x : Af) x = bf2f(f2bf((float)rand() / (float)RAND_MAX - 0.5f));       // values exactly representable in bf16
  for (auto& x : Bf) x = bf2f(f2bf((float)rand() / (float)RAND_MAX - 0.5f));
  std::vector<uint16_t> A(32 * K), Bv0((size_t)K / 2 * 32), Bv1((size_t)K / 2 * 32);
  for (int i = 0; i < 32 * K; ++i) A[i] = f2bf(Af[i]);
  for (int k = 0; k < K; ++k) for (int n = 0; n < 16; ++n) {                         // pack B into [k/2][n][2]
    Bv0[(size_t)(k / 2) * 32 + n * 2 + (k & 1)] = f2bf(Bf[(size_t)k * 32 + n]);
    Bv1[(size_t)(k / 2) * 32 + n * 2 + (k & 1)] = f2bf(Bf[(size_t)k * 32 + 16 + n]);
  }
  alignas(64) float C[32 * 32];
  gemm32x32_bf16(K, A.data(), Bv0.data(), Bv1.data(), C);
  double maxerr = 0;
  for (int i = 0; i < 32; ++i) for (int j = 0; j < 32; ++j) {
    double r = 0; for (int k = 0; k < K; ++k) r += (double)Af[(size_t)i * K + k] * Bf[(size_t)k * 32 + j];
    maxerr = std::fmax(maxerr, std::fabs(r - C[i * 32 + j]));
  }
  std::printf("bf16 32x32x%d tile GEMM: max|err| = %.2e  %s\n", K, maxerr, maxerr < 1e-3 ? "OK" : "FAIL");

  const int reps = 200000;
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < reps; ++r) { gemm32x32_bf16(K, A.data(), Bv0.data(), Bv1.data(), C); asm volatile("" ::: "memory"); }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  hot-cache throughput: %.0f GFLOP/s on one thread (bf16 in, fp32 accumulate)\n", 2.0 * 32 * 32 * K * reps / s / 1e9);

  // int8: C[16x16] (int32) += A[16x64] (s8) * B[64x16] (s8), B packed [k/4][n][4]
  int8_t Ai[16 * 64], Bi[64 * 16], Bvi[16 * 64]; int32_t Ci[16 * 16];
  for (auto& x : Ai) x = (int8_t)(rand() % 255 - 127);
  for (auto& x : Bi) x = (int8_t)(rand() % 255 - 127);
  for (int k = 0; k < 64; ++k) for (int n = 0; n < 16; ++n) Bvi[(k / 4) * 64 + n * 4 + (k & 3)] = Bi[k * 16 + n];
  _tile_zero(0); _tile_loadd(1, Ai, 64); _tile_loadd(2, Bvi, 64); _tile_dpbssd(0, 1, 2); _tile_stored(0, Ci, 64);
  int bad = 0;
  for (int i = 0; i < 16; ++i) for (int j = 0; j < 16; ++j) { int32_t r = 0; for (int k = 0; k < 64; ++k) r += (int)Ai[i * 64 + k] * (int)Bi[k * 16 + j]; bad += r != Ci[i * 16 + j]; }
  std::printf("int8 16x16x64 tile product: %s\n", bad ? "FAIL" : "OK (exact)");
  _tile_release();
  return (maxerr < 1e-3 && !bad) ? 0 : 1;
}
