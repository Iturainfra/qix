#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "csrc/core/spec_budget.h"

namespace tnd::core {
namespace {

// Exhaustive brute-force solver over all k_0..k_{B-1} in [0, row_max_k[i]].
// Only feasible for tiny (B, gamma), used to prove SpecBudgetPlanner's
// O(M log M) greedy prefix sort achieves the exact global optimum.
struct BruteResult {
  std::vector<int32_t> spec_k;
  int32_t total_drafts = 0;
  double expected_rate = 0.0;
};

BruteResult solve_brute_force(const SpecBudgetPlanner& planner,
                              const std::vector<std::vector<double>>& logits,
                              const std::vector<int32_t>& row_max_k) {
  const int32_t bsz = static_cast<int32_t>(logits.size());
  std::vector<std::vector<double>> surv(static_cast<size_t>(bsz));
  std::vector<std::vector<double>> prefix(static_cast<size_t>(bsz));
  for (int32_t i = 0; i < bsz; ++i) {
    const int32_t cap = std::min(planner.max_k(),
                                 std::min(static_cast<int32_t>(logits[i].size()),
                                          row_max_k[i]));
    surv[i].assign(static_cast<size_t>(cap), 0.0);
    if (cap > 0) {
      planner.compute_survival(logits[i].data(), cap, surv[i].data());
    }
    prefix[i].assign(static_cast<size_t>(cap + 1), 0.0);
    for (int32_t j = 0; j < cap; ++j) {
      prefix[i][j + 1] = prefix[i][j] + surv[i][j];
    }
  }

  BruteResult best;
  best.spec_k.assign(static_cast<size_t>(bsz), 0);
  const double base_ms = planner.tier_cost(bsz);
  best.expected_rate = std::isfinite(base_ms) && base_ms > 0.0
                           ? static_cast<double>(bsz) / base_ms
                           : 0.0;

  std::vector<int32_t> cur(static_cast<size_t>(bsz), 0);
  auto dfs = [&](auto& self, int32_t row, int32_t used_m, double sum_s) -> void {
    if (row == bsz) {
      const double t_ms = planner.tier_cost(bsz + used_m);
      if (!std::isfinite(t_ms) || !(t_ms > 0.0)) {
        return;
      }
      const double rate = (static_cast<double>(bsz) + sum_s) / t_ms;
      if (rate > best.expected_rate + 1e-12 ||
          (std::abs(rate - best.expected_rate) <= 1e-12 &&
           used_m < best.total_drafts)) {
        best.expected_rate = rate;
        best.total_drafts = used_m;
        best.spec_k = cur;
      }
      return;
    }
    const int32_t cap = static_cast<int32_t>(surv[row].size());
    for (int32_t k = 0; k <= cap; ++k) {
      cur[row] = k;
      self(self, row + 1, used_m + k, sum_s + prefix[row][k]);
    }
  };
  dfs(dfs, 0, 0, 0.0);
  return best;
}

TEST(SpecBudget, GreedyMatchesBruteForce) {
  std::mt19937 rng(20261228);
  std::uniform_real_distribution<double> logit_dist(-4.0, 4.0);
  std::uniform_real_distribution<double> scale_dist(0.5, 2.0);
  std::uniform_real_distribution<double> bias_dist(-1.0, 1.0);
  std::uniform_real_distribution<double> step_dist(0.1, 4.0);

  for (int trial = 0; trial < 25; ++trial) {
    const int32_t bsz = 1 + (trial % 4);
    const int32_t max_k = 1 + ((trial / 4) % 4);

    SpecBudgetConfig cfg;
    cfg.max_k = max_k;
    cfg.allow_extrapolate = (trial % 3 == 0);
    for (int32_t j = 0; j < max_k; ++j) {
      cfg.calib_a.push_back(scale_dist(rng));
      cfg.calib_b.push_back(bias_dist(rng));
    }

    // Randomized monotone and non-monotone tier cost tables to stress
    // tier-jump trade-offs.
    int32_t t = bsz;
    double ms = 5.0 + step_dist(rng);
    for (int tier = 0; tier < 5; ++tier) {
      cfg.cost_table.push_back(TierCost{t, ms});
      t += 1 + static_cast<int32_t>(rng() % 5);
      ms += step_dist(rng);
    }

    SpecBudgetPlanner planner(cfg);
    std::vector<std::vector<double>> logits(static_cast<size_t>(bsz));
    std::vector<int32_t> caps(static_cast<size_t>(bsz), max_k);
    for (int32_t i = 0; i < bsz; ++i) {
      if (trial % 5 == 0 && i == 0) {
        // Force exact survival ties (c_hat ~= 1.0) to check prefix validity.
        logits[i].assign(static_cast<size_t>(max_k), 50.0);
      } else if (trial % 5 == 1 && i == bsz - 1) {
        caps[i] = 0;
        logits[i].assign(static_cast<size_t>(max_k), 2.0);
      } else {
        logits[i].resize(static_cast<size_t>(max_k));
        for (int32_t j = 0; j < max_k; ++j) {
          logits[i][j] = logit_dist(rng);
        }
      }
    }

    const PlanResult got = planner.plan(logits, caps);
    const BruteResult want = solve_brute_force(planner, logits, caps);

    EXPECT_NEAR(got.expected_rate, want.expected_rate, 1e-11)
        << "trial=" << trial << " bsz=" << bsz << " max_k=" << max_k;

    int32_t sum_k = 0;
    for (int32_t i = 0; i < bsz; ++i) {
      EXPECT_GE(got.spec_k[i], 0);
      EXPECT_LE(got.spec_k[i], caps[i]);
      sum_k += got.spec_k[i];
    }
    EXPECT_EQ(sum_k, got.total_drafts) << "trial=" << trial;

    // Independently recompute expected rate from returned spec_k to confirm
    // contiguous prefix assignment matches reported expected_tokens/rate.
    double check_s = 0.0;
    for (int32_t i = 0; i < bsz; ++i) {
      if (got.spec_k[i] > 0) {
        std::vector<double> s(static_cast<size_t>(got.spec_k[i]));
        planner.compute_survival(logits[i].data(), got.spec_k[i], s.data());
        for (double v : s) {
          check_s += v;
        }
      }
    }
    const double check_cost = planner.tier_cost(bsz + sum_k);
    ASSERT_TRUE(std::isfinite(check_cost));
    EXPECT_NEAR((static_cast<double>(bsz) + check_s) / check_cost,
                got.expected_rate, 1e-12)
        << "trial=" << trial;
  }
}

TEST(SpecBudget, HighBatchSelectsZero) {
  // B300-like bandwidth-then-compute step-cost curve: flat at tiny token counts,
  // strongly super-linear once tokens exceed the memory-bound knee (~128).
  SpecBudgetConfig cfg;
  cfg.max_k = 5;
  cfg.allow_extrapolate = false;
  cfg.cost_table = {
      {1, 10.0},
      {8, 10.4},
      {16, 10.9},
      {32, 11.8},
      {64, 14.0},
      {128, 22.0},
      {256, 52.0},
      {512, 120.0},
      {768, 210.0},
  };
  SpecBudgetPlanner planner(cfg);

  // Even optimistic raw confidences (~0.85 -> logit ~1.73) cannot overcome the
  // steep tier jump from 128 -> 256+ tokens at batch size 128.
  constexpr int32_t kBatch = 128;
  std::vector<std::vector<double>> logits(
      kBatch, std::vector<double>(5, 1.73));
  const PlanResult hi = planner.plan(logits);
  EXPECT_EQ(hi.total_drafts, 0);
  EXPECT_EQ(hi.chosen_tier_tokens, 128);
  for (int32_t k : hi.spec_k) {
    EXPECT_EQ(k, 0);
  }

  // Control: at low batch (B=4), the exact same confidences select drafts.
  std::vector<std::vector<double>> low_logits(
      4, std::vector<double>(5, 1.73));
  const PlanResult lo = planner.plan(low_logits);
  EXPECT_GT(lo.total_drafts, 0);
  EXPECT_GT(lo.expected_rate, lo.baseline_rate);
}

TEST(SpecBudget, TierBoundary) {
  SpecBudgetConfig cfg;
  cfg.max_k = 4;
  cfg.allow_extrapolate = false;
  // Unsorted input verifies internal ascending sort by max_tokens.
  cfg.cost_table = {
      {12, 20.0},
      {8, 10.0},
      {10, 10.2},  // cheap extension right up to 10 tokens
      {8, 11.0},   // duplicate max_tokens: planner must keep min cost (10.0)
  };
  SpecBudgetPlanner planner(cfg);

  int32_t tier = 0;
  EXPECT_DOUBLE_EQ(planner.tier_cost(1, &tier), 10.0);
  EXPECT_EQ(tier, 8);
  EXPECT_DOUBLE_EQ(planner.tier_cost(8, &tier), 10.0);
  EXPECT_EQ(tier, 8);
  EXPECT_DOUBLE_EQ(planner.tier_cost(9, &tier), 10.2);
  EXPECT_EQ(tier, 10);
  EXPECT_DOUBLE_EQ(planner.tier_cost(10, &tier), 10.2);
  EXPECT_EQ(tier, 10);
  EXPECT_DOUBLE_EQ(planner.tier_cost(11, &tier), 20.0);
  EXPECT_EQ(tier, 12);
  // Past the largest captured tier with allow_extrapolate=false -> +inf.
  EXPECT_FALSE(std::isfinite(planner.tier_cost(13, &tier)));
  EXPECT_EQ(tier, 0);

  // Batch size 8 with very high confidences fills the cheap 10-token tier (m=2)
  // and stops before the cliff at 11 -> 12 tokens.
  std::vector<std::vector<double>> logits(8, std::vector<double>(4, 5.0));
  const PlanResult res = planner.plan(logits);
  EXPECT_EQ(res.total_drafts, 2);
  EXPECT_EQ(res.chosen_tier_tokens, 10);

  // With batch size 12 at the top of the table, no draft may spill past 12.
  std::vector<std::vector<double>> cap_logits(12, std::vector<double>(4, 5.0));
  const PlanResult capped = planner.plan(cap_logits);
  EXPECT_EQ(capped.total_drafts, 0);
  EXPECT_EQ(capped.chosen_tier_tokens, 12);

  // Enabling extrapolation allows stepping past the last captured tier.
  cfg.allow_extrapolate = true;
  SpecBudgetPlanner ext_planner(cfg);
  int32_t ext_tier = 0;
  const double ext_cost = ext_planner.tier_cost(14, &ext_tier);
  EXPECT_TRUE(std::isfinite(ext_cost));
  EXPECT_EQ(ext_tier, 14);
  EXPECT_NEAR(ext_cost, 29.8, 1e-9);
}

TEST(SpecBudget, GovernorTurnsOff) {
  constexpr int32_t kWindow = 3;
  constexpr int32_t kReprobe = 5;
  SpecGovernor gov(kWindow, kReprobe, 0.0);

  SpecBudgetConfig cfg;
  cfg.max_k = 3;
  cfg.cost_table = {{4, 10.0}, {16, 10.5}};
  SpecBudgetPlanner planner(cfg);
  std::vector<std::vector<double>> logits(4, std::vector<double>(3, 4.0));

  // W-1 consecutive losing steps leave speculation enabled.
  for (int i = 0; i < kWindow - 1; ++i) {
    EXPECT_TRUE(gov.allow_spec());
    gov.observe(/*batch_size=*/4, /*emitted_tokens=*/4,
                /*step_ms=*/12.0, /*baseline_step_ms=*/10.0);
    EXPECT_FALSE(gov.is_disabled());
  }

  // A winning step resets the consecutive-loss streak.
  EXPECT_TRUE(gov.allow_spec());
  gov.observe(4, 8, 11.0, 10.0);
  EXPECT_EQ(gov.below_count(), 0);
  EXPECT_FALSE(gov.is_disabled());

  // Now hit W consecutive losing steps -> governor turns speculation OFF.
  for (int i = 0; i < kWindow; ++i) {
    EXPECT_TRUE(gov.allow_spec());
    gov.observe(4, 4, 12.0, 10.0);
  }
  EXPECT_TRUE(gov.is_disabled());

  // Stays OFF for kReprobe - 1 steps; planner forces all spec_k == 0.
  for (int i = 0; i < kReprobe - 1; ++i) {
    const PlanResult blocked = planner.plan(logits, {}, &gov);
    EXPECT_TRUE(blocked.governor_blocked);
    EXPECT_EQ(blocked.total_drafts, 0);
    EXPECT_TRUE(gov.is_disabled());
  }

  // On step kReprobe, governor allows one re-probe; a losing probe keeps it OFF.
  const PlanResult probe_fail = planner.plan(logits, {}, &gov);
  EXPECT_FALSE(probe_fail.governor_blocked);
  EXPECT_GT(probe_fail.total_drafts, 0);
  EXPECT_EQ(gov.reprobe_count(), 1);
  gov.observe(4, 4, 12.0, 10.0);
  EXPECT_TRUE(gov.is_disabled());

  // Wait another kReprobe - 1 steps, then win the re-probe -> re-enables.
  for (int i = 0; i < kReprobe - 1; ++i) {
    EXPECT_FALSE(gov.allow_spec());
  }
  EXPECT_TRUE(gov.allow_spec());
  EXPECT_EQ(gov.reprobe_count(), 2);
  gov.observe(4, 10, 11.0, 10.0);
  EXPECT_FALSE(gov.is_disabled());
  EXPECT_EQ(gov.below_count(), 0);
}

TEST(SpecBudget, EmaBiasCalibration) {
  SpecBudgetConfig cfg;
  cfg.max_k = 2;
  cfg.calib_a = {1.0, 1.0};
  cfg.calib_b = {0.0, 0.0};
  cfg.bias_ema_lr = 0.05;
  cfg.bias_clamp = 2.0;
  SpecBudgetPlanner planner(cfg);

  // Position 0 starts at logit 0 -> c_hat = 0.5, but empirical accept rate is 0.9.
  // Position 1 starts at logit 0 -> c_hat = 0.5, but empirical accept rate is 0.1.
  const double p0_init = planner.calibrate(0, 0.0);
  const double p1_init = planner.calibrate(1, 0.0);
  EXPECT_NEAR(p0_init, 0.5, 1e-12);
  EXPECT_NEAR(p1_init, 0.5, 1e-12);

  double p0_prev = p0_init;
  double p1_prev = p1_init;
  for (int step = 0; step < 120; ++step) {
    // Alternating deterministic stream matching 90% and 10% rates.
    const double y0 = (step % 10 != 0) ? 1.0 : 0.0;
    const double y1 = (step % 10 == 0) ? 1.0 : 0.0;
    planner.update_calibration(0, 0.0, y0);
    planner.update_calibration(1, 0.0, y1);
    if (step == 20) {
      EXPECT_GT(planner.calibrate(0, 0.0), p0_prev);
      EXPECT_LT(planner.calibrate(1, 0.0), p1_prev);
      p0_prev = planner.calibrate(0, 0.0);
      p1_prev = planner.calibrate(1, 0.0);
    }
  }
  const double p0_final = planner.calibrate(0, 0.0);
  const double p1_final = planner.calibrate(1, 0.0);
  EXPECT_GT(p0_final, 0.78);
  EXPECT_LT(p0_final, SpecBudgetPlanner::sigmoid(cfg.bias_clamp) + 1e-9);
  EXPECT_LT(p1_final, 0.22);
  EXPECT_GT(p1_final, SpecBudgetPlanner::sigmoid(-cfg.bias_clamp) - 1e-9);

  // Extreme updates must respect bias_clamp.
  for (int step = 0; step < 500; ++step) {
    planner.update_calibration(0, 0.0, 1.0);
    planner.update_calibration(1, 0.0, 0.0);
  }
  EXPECT_DOUBLE_EQ(planner.calib_bias(0), cfg.bias_clamp);
  EXPECT_DOUBLE_EQ(planner.calib_bias(1), -cfg.bias_clamp);

  // observe_row_calibration updates accepted positions to 1 and only the first
  // rejected position to 0 (positions past the first reject stay censored).
  SpecBudgetConfig obs_cfg;
  obs_cfg.max_k = 3;
  obs_cfg.bias_ema_lr = 0.1;
  SpecBudgetPlanner obs(obs_cfg);
  const double raw[3] = {0.0, 0.0, 0.0};
  obs.observe_row_calibration(raw, /*draft_len=*/3, /*accepted_drafts=*/1);
  EXPECT_GT(obs.calib_bias(0), 0.0);
  EXPECT_LT(obs.calib_bias(1), 0.0);
  EXPECT_DOUBLE_EQ(obs.calib_bias(2), 0.0);
}

}  // namespace
}  // namespace tnd::core
