#pragma once

// DSpark D6: C++ confidence-based speculative budget planner and governor.
//
// Host-only C++17 (no CUDA, no Torch, no pybind11). Compiled into
// libtnd_paged_core.so alongside spec_proposer.{h,cpp}.
//
// Model:
//   - Calibrated per-draft acceptance probability:
//       c_hat_j = sigmoid(a_j * z_j + b_j)
//     where a_j, b_j are Sequential Temperature Scaling parameters fit offline
//     (and b_j is optionally refined online via an EMA / logistic-residual
//     bias update).
//   - Per-row survival curve (monotone non-increasing in j):
//       S_ij = prod_{l=0}^{j} c_hat_il
//   - Optimal per-row verify budget spec_k[row] given measured step-cost table
//     T(tier):
//       max_{k_0..k_{B-1}} (B + sum_i sum_{j < k_i} S_ij) / T(tier(B + sum_i k_i))
//     Because S_ij is monotone non-increasing along j for every row, sorting
//     all (S_ij, j, row) globally by (S desc, j asc, row asc) guarantees every
//     prefix top-m subset forms valid per-row prefixes and achieves the exact
//     global optimum in O(M log M) where M = sum_i gamma_i <= B * max_k.
//   - Governor: sets spec_k = 0 for all rows when realized tok/s falls below
//     baseline B / T(B) for W consecutive steps, and re-probes every N steps.

#include <cstdint>
#include <vector>

namespace tnd::core {

struct TierCost {
  int32_t max_tokens = 0;
  double step_ms = 0.0;
};

struct SpecBudgetConfig {
  // UNMEASURED: the longest draft per row, the V4.1 DSpark block length; an acceptance-length
  // histogram on V4.1 would set it.
  int32_t max_k = 5;
  // Offline STS calibration parameters per draft position j in [0, max_k).
  // Empty defaults to identity scale (a_j = 1.0) and zero bias (b_j = 0.0).
  std::vector<double> calib_a;
  std::vector<double> calib_b;
  // Online EMA bias update step size (log-loss gradient b_j += lr * (y - c_hat)).
  // UNMEASURED: the online bias step and its clamp (logit units); no calibration run on
  // V4.1 confidence logits sets them.
  double bias_ema_lr = 0.05;
  double bias_clamp = 6.0;
  double prob_eps = 1e-6;
  // Minimum fractional rate improvement over m = 0 required to spend drafts.
  double min_gain_margin = 0.0;
  // If false, total tokens B + m exceeding cost_table.back().max_tokens is
  // rejected (infinite cost) so the planner never exceeds captured tiers.
  bool allow_extrapolate = false;
  // Governor parameters: disable after `governor_window` consecutive losing
  // steps, then re-probe every `governor_reprobe_interval` steps. UNMEASURED: no served run
  // of the governor sets either count.
  int32_t governor_window = 8;
  int32_t governor_reprobe_interval = 32;
  double governor_margin = 0.0;
  // Measured step-cost table (sorted automatically by max_tokens ascending).
  std::vector<TierCost> cost_table;
};

struct PlanResult {
  std::vector<int32_t> spec_k;
  int32_t total_drafts = 0;
  int32_t chosen_tier_tokens = 0;
  double expected_tokens = 0.0;
  double expected_rate = 0.0;   // expected tokens / ms
  double baseline_rate = 0.0;   // B / T(tier(B)) tokens / ms
  bool governor_blocked = false;
};

class SpecGovernor {
 public:
  explicit SpecGovernor(const SpecBudgetConfig& cfg);
  SpecGovernor(int32_t window, int32_t reprobe_interval, double margin = 0.0);

  // Advances disabled re-probe counter when off; returns true when drafting
  // is permitted for the current step (either enabled or executing a re-probe).
  bool allow_spec();

  // Read-only state queries.
  bool is_disabled() const { return disabled_; }
  bool in_reprobe() const { return in_reprobe_; }
  int32_t below_count() const { return below_count_; }
  int32_t steps_since_probe() const { return steps_since_probe_; }
  int64_t reprobe_count() const { return reprobe_count_; }
  int64_t disabled_steps() const { return disabled_steps_; }
  int64_t total_steps() const { return total_steps_; }

  // Record one completed speculative (or re-probe) step against baseline B / T(B).
  void observe(int32_t batch_size, int32_t emitted_tokens,
               double step_ms, double baseline_step_ms);

  void reset();

 private:
  int32_t window_ = 8;              // overwritten by the constructor (SpecBudgetConfig)
  int32_t reprobe_interval_ = 32;   // overwritten by the constructor (SpecBudgetConfig)
  double margin_ = 0.0;

  bool disabled_ = false;
  bool in_reprobe_ = false;
  int32_t below_count_ = 0;
  int32_t steps_since_probe_ = 0;
  int64_t reprobe_count_ = 0;
  int64_t disabled_steps_ = 0;
  int64_t total_steps_ = 0;
};

class SpecBudgetPlanner {
 public:
  explicit SpecBudgetPlanner(const SpecBudgetConfig& cfg);

  // Replace or install the measured tier step-cost table (sorted internally).
  void set_cost_table(std::vector<TierCost> cost_table);
  const std::vector<TierCost>& cost_table() const { return cost_table_; }

  // Calibrated acceptance probability c_hat_j = sigmoid(a_j * z_j + b_j).
  double calibrate(int32_t draft_pos, double raw_logit) const;

  // Monotone non-increasing survival curve S[j] = prod_{l<=j} c_hat_l.
  void compute_survival(const double* raw_logits, int32_t len,
                        double* out_survival) const;

  // Online EMA bias update for one observed draft outcome (y in {0, 1}).
  void update_calibration(int32_t draft_pos, double raw_logit, double accepted);

  // Update calibration for a whole row given raw draft logits and the number
  // of accepted draft tokens in [0, draft_len]. Stops at the first rejection
  // (observed outcomes: 1 for j < accepted, 0 for j == accepted if j < draft_len).
  void observe_row_calibration(const double* raw_logits, int32_t draft_len,
                               int32_t accepted_drafts);

  double calib_scale(int32_t draft_pos) const;
  double calib_bias(int32_t draft_pos) const;
  int32_t max_k() const { return cfg_.max_k; }

  // Return tier step cost T(tier(total_tokens)) in ms and matched tier width.
  // Returns +inf cost and tier_tokens = 0 when exceeding the table without
  // extrapolation enabled.
  double tier_cost(int32_t total_tokens, int32_t* out_tier_tokens = nullptr) const;

  // Compute optimal per-row spec_k via greedy prefix selection over the
  // sorted global survival entries (O(M log M)).
  //
  //   conf_logits: flat row-major [batch_size * stride] raw confidence logits.
  //   stride:      columns per row (>= max_k or per-row max).
  //   row_max_k:   optional [batch_size] per-row cap (nullptr = cfg.max_k).
  //   gov:         optional SpecGovernor; when it blocks drafting, returns all 0.
  PlanResult plan(int32_t batch_size, const double* conf_logits, int32_t stride,
                  const int32_t* row_max_k = nullptr,
                  SpecGovernor* gov = nullptr) const;

  // Convenience overload over vectors of per-row confidence logits.
  PlanResult plan(const std::vector<std::vector<double>>& row_logits,
                  const std::vector<int32_t>& row_max_k = {},
                  SpecGovernor* gov = nullptr) const;

  static double sigmoid(double x);

 private:
  struct Candidate {
    double survival = 0.0;
    int32_t draft_pos = 0;
    int32_t row = 0;
  };

  SpecBudgetConfig cfg_;
  std::vector<double> a_;
  std::vector<double> b_;
  std::vector<TierCost> cost_table_;
};

}  // namespace tnd::core
