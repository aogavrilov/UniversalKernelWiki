#!/usr/bin/env bash
# Build and run the verified examples that match this machine. Usage: bash examples/run_examples.sh [outdir]
# x86-64: builds what the CPU flags allow. AArch64 native: builds NEON/SVE/SME when supported.
# x86 host with aarch64-linux-gnu-gcc + qemu-aarch64 (+ clang for SME): also cross-builds the Arm examples and runs them under QEMU
# (functional check only, QEMU says nothing about speed).
set -u
cd "$(dirname "$0")"
OUT="${1:-/tmp/cpukernelwiki-examples}"; mkdir -p "$OUT"
CXX="${CXX:-g++}"; CC="${CC:-gcc}"
flags=" $(grep -m1 -E '^(flags|Features)' /proc/cpuinfo 2>/dev/null | cut -d: -f2) "
has() { [[ "$flags" == *" $1 "* ]]; }
run() { echo; echo "### $*"; "$@"; echo "(exit $?)"; }
arch="$(uname -m)"

if [[ "$arch" == x86_64 ]]; then
  $CXX -O3 -march=native x86_sgemm_ukernel.cpp -o "$OUT/sgemm_uk" && run "$OUT/sgemm_uk"
  $CXX -O2 -mavx2 -mfma x86_denormals.cpp -o "$OUT/denormals" && run "$OUT/denormals"
  $CXX -O2 -mavx2 -mfma $(has avx512f && echo -mavx512f) x86_simd_basics.cpp -o "$OUT/simd_basics" && run "$OUT/simd_basics"
  $CXX -O3 -march=native x86_sgemm_blocked.cpp -o "$OUT/sgemm_blocked" && run "$OUT/sgemm_blocked"
  $CXX -O3 -mavx2 -mfma x86_softmax_exp.cpp -o "$OUT/softmax_exp" && run "$OUT/softmax_exp"
  $CXX -O3 -mavx2 x86_transpose_blocking.cpp -o "$OUT/transpose" && run "$OUT/transpose"
  $CXX -O3 dispatch_target_clones.cpp -o "$OUT/dispatch" && run "$OUT/dispatch"
  $CXX -O2 linux_hugepage_random_access.cpp -o "$OUT/hugepage" 2>/dev/null && run "$OUT/hugepage"
  $CXX -O2 -std=c++17 -I. highway_dot.cpp -lhwy -o "$OUT/highway_dot" 2>/dev/null && run "$OUT/highway_dot"   # needs libhwy-dev
  $CXX -O2 -pthread false_sharing.cpp -o "$OUT/false_sharing" && run "$OUT/false_sharing"
  if has avx512f; then
    $CXX -O3 -mavx512f -pthread x86_stream_triad_nt.cpp -o "$OUT/triad" && run "$OUT/triad"
    $CXX -O2 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mavxvnni -mavx2 x86_int8_dot.cpp -o "$OUT/int8_dot" 2>/dev/null && run "$OUT/int8_dot"
  fi
  if has amx_tile; then $CXX -O2 -mamx-tile -mamx-bf16 -mamx-int8 x86_amx_gemm.cpp -o "$OUT/amx_gemm" && run "$OUT/amx_gemm"; fi
  if command -v qemu-aarch64 >/dev/null && command -v aarch64-linux-gnu-gcc >/dev/null; then
    A="aarch64-linux-gnu-gcc -O2 -static"
    $A -march=armv8.6-a+dotprod+i8mm arm_neon_dotprod_i8mm.c -o "$OUT/neon_dot" && run qemu-aarch64 -cpu max "$OUT/neon_dot"
    $A -march=armv8.2-a+fp16 arm_neon_basics.c -lm -o "$OUT/neon_basics" && run qemu-aarch64 -cpu max "$OUT/neon_basics"
    $A -march=armv8.2-a+sve arm_sve_vla.c -lm -o "$OUT/sve_vla" && for vq in 1 2 4; do run qemu-aarch64 -cpu "max,sve-max-vq=$vq" "$OUT/sve_vla"; done
    if command -v clang >/dev/null; then
      clang --target=aarch64-linux-gnu -march=armv9-a+sme -O2 -isystem /usr/aarch64-linux-gnu/include -c arm_sme_fmopa.c -o "$OUT/sme.o" \
        && aarch64-linux-gnu-gcc -static "$OUT/sme.o" -lm -o "$OUT/sme_fmopa" && for v in 128 256 512; do run qemu-aarch64 -cpu "max,sme$v=on" "$OUT/sme_fmopa"; done
    fi
  fi
elif [[ "$arch" == aarch64 || "$arch" == arm64 ]]; then
  $CC -O2 -mcpu=native arm_neon_dotprod_i8mm.c -o "$OUT/neon_dot" && run "$OUT/neon_dot"
  if has sve; then $CC -O2 -mcpu=native arm_sve_vla.c -lm -o "$OUT/sve_vla" && run "$OUT/sve_vla"; fi
  if has sme || [[ "$(uname -s)" == Darwin ]]; then clang -O2 arm_sme_fmopa.c -o "$OUT/sme_fmopa" -lm -mcpu=native 2>/dev/null && run "$OUT/sme_fmopa"; fi
fi
