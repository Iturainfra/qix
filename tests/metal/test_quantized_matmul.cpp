#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "csrc/metal/ops.h"

using namespace tnd::metal;

namespace {

uint16_t to_bits(float v, DType dt) {
  if (dt == DType::kF16) {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
  }
  uint32_t u;
  std::memcpy(&u, &v, 4);
  u += 0x7fff + ((u >> 16) & 1);  // round to nearest even; the test values are finite
  return static_cast<uint16_t>(u >> 16);
}

float from_bits(uint16_t b, DType dt) {
  if (dt == DType::kF16) {
    _Float16 h;
    std::memcpy(&h, &b, 2);
    return static_cast<float>(h);
  }
  uint32_t u = uint32_t(b) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

struct Case {
  int rows, cols;
};

// Runs one product on the GPU and checks every output against a CPU reference that dequantizes W in
// float and multiplies in double, from the same rounded inputs.
void run_case(MetalContext &ctx, std::mt19937 &rng, DType dt, int bits, int group, int m, Case shape) {
  const int rows = shape.rows, cols = shape.cols, groups = cols / group;
  const size_t words = size_t(rows) * cols * bits / 32;
  std::uniform_real_distribution<float> ux(-1.f, 1.f), us(0.001f, 0.01f), ub(-0.05f, 0.05f);

  QuantMatrix w;
  w.rows = rows;
  w.cols = cols;
  w.bits = bits;
  w.group_size = group;
  w.scale_dtype = dt;
  w.weight = ctx.allocate(words * 4);
  w.scales = ctx.allocate(size_t(rows) * groups * 2);
  w.biases = ctx.allocate(size_t(rows) * groups * 2);
  Buffer x = ctx.allocate(size_t(m) * cols * 2), out = ctx.allocate(size_t(m) * rows * 2);
  ASSERT_TRUE(w.weight && w.scales && w.biases && x && out);

  auto *wq = static_cast<uint32_t *>(ctx.contents(w.weight));
  auto *sc = static_cast<uint16_t *>(ctx.contents(w.scales));
  auto *bi = static_cast<uint16_t *>(ctx.contents(w.biases));
  auto *xv = static_cast<uint16_t *>(ctx.contents(x));
  for (size_t i = 0; i < words; ++i) wq[i] = static_cast<uint32_t>(rng());
  for (size_t i = 0; i < size_t(rows) * groups; ++i) {
    sc[i] = to_bits(us(rng), dt);
    bi[i] = to_bits(ub(rng), dt);
  }
  for (size_t i = 0; i < size_t(m) * cols; ++i) xv[i] = to_bits(ux(rng), dt);

  auto s = ctx.new_stream();
  quantized_matmul(ctx, *s, dt, x, m, w, out);
  std::string err;
  ASSERT_TRUE(s->wait(&err)) << err;

  // Tolerance. Every product x[k] * W[r, k] carries at most one rounding to the activation type: the
  // qmm kernels store the dequantized W in T, the qmv kernels keep it in float. Float accumulation over
  // K <= 8192 terms adds under 2^-11 relative, below one T ulp. The output is rounded to T once.
  // So |gpu - ref| <= r * sum |x W| + r * |ref|, r the unit roundoff of T (2^-11 f16, 2^-8 bf16). The
  // check uses u = 2r, one ulp at 1.0, as slack for fast math.
  const double u = dt == DType::kF16 ? std::ldexp(1.0, -10) : std::ldexp(1.0, -7);
  const uint32_t mask = (1u << bits) - 1;
  std::vector<float> wrow(cols);
  const auto *got = static_cast<const uint16_t *>(ctx.contents(out));
  int bad = 0;
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < cols; ++k) {
      const size_t bit = (size_t(r) * cols + k) * bits;
      const uint32_t q = (wq[bit / 32] >> (bit % 32)) & mask;
      const size_t g = size_t(r) * groups + k / group;
      wrow[k] = from_bits(sc[g], dt) * float(q) + from_bits(bi[g], dt);
    }
    for (int i = 0; i < m; ++i) {
      double ref = 0, mag = 0;
      for (int k = 0; k < cols; ++k) {
        const double p = double(from_bits(xv[size_t(i) * cols + k], dt)) * wrow[k];
        ref += p;
        mag += std::fabs(p);
      }
      const double v = from_bits(got[size_t(i) * rows + r], dt);
      const double tol = u * mag + u * std::fabs(ref) + 1e-6;
      if (!(std::fabs(v - ref) <= tol) && bad++ < 5)
        ADD_FAILURE() << (dt == DType::kF16 ? "f16" : "bf16") << " bits " << bits << " group " << group << " m " << m
                      << " " << rows << "x" << cols << " out[" << i << "," << r << "] = " << v << ", ref " << ref
                      << ", tol " << tol;
    }
  }
  EXPECT_EQ(bad, 0) << "mismatches for bits " << bits << " group " << group << " m " << m << " " << rows << "x" << cols;
}

}  // namespace

// On an M4 (generation 16) these shapes reach every kernel the dispatch picks: K = 128 takes qmv_quad
// and, at m 64 with group 128, the unaligned qmm_t;
// 1024 x 1024 takes qmv_fast (m 1), qmv_mma with one and two row tiles (m 7, 12) and split-K (m 64);
// 100 x 512 takes qmv_fast with partial rows, qmv_wide and unaligned split-K; 72 x 384 takes the plain
// qmv; 8192 x 128 at m 64 fills 512 threadgroups and takes qmm_t.
TEST(QuantizedMatmul, MatchesADequantizedReferenceOnEveryKernelPath) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  std::mt19937 rng(7);
  const Case shapes[] = {{100, 128}, {1024, 1024}, {100, 512}, {72, 384}, {8192, 128}};
  for (DType dt : {DType::kBF16, DType::kF16})
    for (int bits : {4, 8})
      for (int group : {32, 64, 128})
        for (int m : {1, 7, 12, 64})
          for (Case shape : shapes) {
            if (shape.cols % group != 0) continue;
            if (shape.rows == 8192 && m != 64) continue;  // only there to fill the qmm_t grid
            run_case(*ctx, rng, dt, bits, group, m, shape);
          }
}

TEST(QuantizedMatmul, RefusesWhatTheKernelsCannotRun) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  Buffer b = ctx->allocate(1 << 16);
  ASSERT_TRUE(b);
  QuantMatrix ok;
  ok.weight = ok.scales = ok.biases = b;
  ok.rows = 64;
  ok.cols = 256;
  ok.bits = 4;
  ok.group_size = 64;
  ok.scale_dtype = DType::kBF16;
  auto s = ctx->new_stream();
  auto refuses = [&](DType dt, QuantMatrix w, const char *needle) {
    try {
      quantized_matmul(*ctx, *s, dt, b, 1, w, b.at(1 << 15));
      ADD_FAILURE() << "accepted, expected a refusal naming '" << needle << "'";
    } catch (const std::invalid_argument &e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos) << e.what();
    }
  };
  QuantMatrix w = ok;
  w.bits = 3;
  refuses(DType::kBF16, w, "bits");
  w = ok;
  w.group_size = 16;
  refuses(DType::kBF16, w, "group_size");
  w = ok;
  w.cols = 320;  // 5 groups of 64, but not with group 128
  w.group_size = 128;
  refuses(DType::kBF16, w, "not a multiple");
  refuses(DType::kF32, ok, "activation type");
  refuses(DType::kF16, ok, "scale_dtype");
  w = ok;
  w.biases = Buffer{};
  refuses(DType::kBF16, w, "biases");
  w = ok;
  w.mode = QuantMode::kMxfp4;
  w.biases = Buffer{};
  refuses(DType::kBF16, w, "MXFP4 is 4 bits with group_size 32");
  ASSERT_TRUE(s->wait(&err)) << err;  // nothing was encoded
}

// w.bias adds a second dispatch. The reference is the product without it, plus the bias, rounded once: m 1,
// 7 and 64 of 1024 x 1024 take the qmv, qmv_mma and split-K kernels.
TEST(QuantizedMatmul, AddsTheBiasToEveryRow) {
  std::string err;
  auto ctx = MetalContext::create(&err);
  ASSERT_TRUE(ctx) << err;
  std::mt19937 rng(21);
  std::uniform_real_distribution<float> ux(-1.f, 1.f), us(0.001f, 0.01f), ub(-3.f, 3.f);
  const int rows = 1024, cols = 1024, group = 64;
  for (DType dt : {DType::kBF16, DType::kF16}) {
    for (DType bt : {dt, DType::kF32}) {
      for (int m : {1, 7, 64}) {
        QuantMatrix w;
        w.rows = rows;
        w.cols = cols;
        w.bits = 4;
        w.group_size = group;
        w.scale_dtype = dt;
        w.weight = ctx->allocate(size_t(rows) * cols / 2);
        w.scales = ctx->allocate(size_t(rows) * cols / group * 2);
        w.biases = ctx->allocate(size_t(rows) * cols / group * 2);
        Buffer bias = ctx->allocate(rows * dtype_size(bt)), x = ctx->allocate(size_t(m) * cols * 2);
        Buffer plain = ctx->allocate(size_t(m) * rows * 2), with = ctx->allocate(size_t(m) * rows * 2);
        for (size_t i = 0; i < size_t(rows) * cols / 8; ++i) static_cast<uint32_t *>(ctx->contents(w.weight))[i] = rng();
        for (size_t i = 0; i < size_t(rows) * cols / group; ++i) {
          static_cast<uint16_t *>(ctx->contents(w.scales))[i] = to_bits(us(rng), dt);
          static_cast<uint16_t *>(ctx->contents(w.biases))[i] = to_bits(-us(rng), dt);
        }
        for (size_t i = 0; i < size_t(m) * cols; ++i) static_cast<uint16_t *>(ctx->contents(x))[i] = to_bits(ux(rng), dt);
        std::vector<float> b(rows);
        for (int r = 0; r < rows; ++r) {
          b[r] = ub(rng);
          if (bt == DType::kF32) {
            static_cast<float *>(ctx->contents(bias))[r] = b[r];
          } else {
            static_cast<uint16_t *>(ctx->contents(bias))[r] = to_bits(b[r], bt);
            b[r] = from_bits(to_bits(b[r], bt), bt);
          }
        }
        auto s = ctx->new_stream();
        quantized_matmul(*ctx, *s, dt, x, m, w, plain);
        w.bias = bias;
        w.bias_dtype = bt;
        s->barrier();
        quantized_matmul(*ctx, *s, dt, x, m, w, with);
        ASSERT_TRUE(s->wait(&err)) << err;
        const auto *p = static_cast<const uint16_t *>(ctx->contents(plain));
        const auto *g = static_cast<const uint16_t *>(ctx->contents(with));
        int bad = 0;
        for (size_t i = 0; i < size_t(m) * rows; ++i)
          bad += g[i] != to_bits(from_bits(p[i], dt) + b[i % rows], dt);
        EXPECT_EQ(bad, 0) << "m " << m << " activation " << int(dt) << " bias " << int(bt);
      }
    }
  }
}
