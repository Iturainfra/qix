#include "csrc/core/spec_budget.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tnd::core {

// ============================================================================
// SpecGovernor
// ============================================================================

SpecGovernor::SpecGovernor(const SpecBudgetConfig& cfg)
    : SpecGovernor(cfg.governor_window,
                   cfg.governor_reprobe_interval,
                   cfg.governor_margin) {}

SpecGovernor::SpecGovernor(int32_t window, int32_t reprobe_interval,
                           double margin)
    : window_(std::max<int32_t>(1, window)),
      reprobe_interval_(std::max<int32_t>(1, reprobe_interval)),
      margin_(std::max(0.0, margin)) {}

bool SpecGovernor::allow_spec() {
  ++total_steps_;
  if (!disabled_) {
    return true;
  }
  ++steps_since_probe_;
  if (steps_since_probe_ >= reprobe_interval_) {
    steps_since_probe_ = 0;
    in_reprobe_ = true;
    ++reprobe_count_;
    return true;
  }
  ++disabled_steps_;
  in_reprobe_ = false;
  return false;
}

void SpecGovernor::observe(int32_t batch_size, int32_t emitted_tokens,
                           double step_ms, double baseline_step_ms) {
  if (batch_size <= 0 || emitted_tokens <= 0 ||
      !(step_ms > 0.0) || !(baseline_step_ms > 0.0) ||
      !std::isfinite(step_ms) || !std::isfinite(baseline_step_ms)) {
    return;
  }
  const double realized_rate = static_cast<double>(emitted_tokens) / step_ms;
  const double baseline_rate =
      static_cast<double>(batch_size) / baseline_step_ms;
  const double threshold = baseline_rate * (1.0 - margin_);

  if (disabled_) {
    if (!in_reprobe_) {
      return;
    }
    in_reprobe_ = false;
    steps_since_probe_ = 0;
    if (realized_rate >= threshold) {
      disabled_ = false;
      below_count_ = 0;
    }
    return;
  }

  if (realized_rate < threshold) {
    ++below_count_;
    if (below_count_ >= window_) {
      disabled_ = true;
      below_count_ = 0;
      steps_since_probe_ = 0;
      in_reprobe_ = false;
    }
  } else {
    below_count_ = 0;
  }
}

void SpecGovernor::reset() {
  disabled_ = false;
  in_reprobe_ = false;
  below_count_ = 0;
  steps_since_probe_ = 0;
  reprobe_count_ = 0;
  disabled_steps_ = 0;
  total_steps_ = 0;
}

// ============================================================================
// SpecBudgetPlanner
// ============================================================================

double SpecBudgetPlanner::sigmoid(double x) {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

SpecBudgetPlanner::SpecBudgetPlanner(const SpecBudgetConfig& cfg) : cfg_(cfg) {
  if (cfg_.max_k < 0) {
    throw std::invalid_argument("SpecBudgetConfig::max_k must be >= 0");
  }
  const size_t k = static_cast<size_t>(std::max<int32_t>(1, cfg_.max_k));
  a_.assign(k, 1.0);
  b_.assign(k, 0.0);
  for (size_t j = 0; j < std::min(k, cfg_.calib_a.size()); ++j) {
    a_[j] = cfg_.calib_a[j];
  }
  for (size_t j = 0; j < std::min(k, cfg_.calib_b.size()); ++j) {
    b_[j] = std::clamp(cfg_.calib_b[j], -cfg_.bias_clamp, cfg_.bias_clamp);
  }
  set_cost_table(cfg_.cost_table);
}

void SpecBudgetPlanner::set_cost_table(std::vector<TierCost> cost_table) {
  std::sort(cost_table.begin(), cost_table.end(),
            [](const TierCost& lhs, const TierCost& rhs) {
              if (lhs.max_tokens != rhs.max_tokens) {
                return lhs.max_tokens < rhs.max_tokens;
              }
              return lhs.step_ms < rhs.step_ms;
            });
  cost_table_.clear();
  for (const TierCost& tc : cost_table) {
    if (tc.max_tokens <= 0 || !(tc.step_ms > 0.0) || !std::isfinite(tc.step_ms)) {
      continue;
    }
    if (!cost_table_.empty() && cost_table_.back().max_tokens == tc.max_tokens) {
      cost_table_.back().step_ms = std::min(cost_table_.back().step_ms, tc.step_ms);
    } else {
      cost_table_.push_back(tc);
    }
  }
}

double SpecBudgetPlanner::calib_scale(int32_t draft_pos) const {
  if (draft_pos < 0 || static_cast<size_t>(draft_pos) >= a_.size()) {
    return 1.0;
  }
  return a_[static_cast<size_t>(draft_pos)];
}

double SpecBudgetPlanner::calib_bias(int32_t draft_pos) const {
  if (draft_pos < 0 || static_cast<size_t>(draft_pos) >= b_.size()) {
    return 0.0;
  }
  return b_[static_cast<size_t>(draft_pos)];
}

double SpecBudgetPlanner::calibrate(int32_t draft_pos, double raw_logit) const {
  const double z = calib_scale(draft_pos) * raw_logit + calib_bias(draft_pos);
  const double p = sigmoid(z);
  const double eps = std::clamp(cfg_.prob_eps, 0.0, 0.25);
  return std::clamp(p, eps, 1.0 - eps);
}

void SpecBudgetPlanner::compute_survival(const double* raw_logits, int32_t len,
                                         double* out_survival) const {
  double surv = 1.0;
  for (int32_t j = 0; j < len; ++j) {
    const double c = calibrate(j, raw_logits[j]);
    surv *= c;
    out_survival[j] = surv;
  }
}

void SpecBudgetPlanner::update_calibration(int32_t draft_pos, double raw_logit,
                                           double accepted) {
  if (draft_pos < 0 || static_cast<size_t>(draft_pos) >= b_.size()) {
    return;
  }
  const double y = std::clamp(accepted, 0.0, 1.0);
  const double pred = calibrate(draft_pos, raw_logit);
  const size_t idx = static_cast<size_t>(draft_pos);
  const double updated = b_[idx] + cfg_.bias_ema_lr * (y - pred);
  b_[idx] = std::clamp(updated, -cfg_.bias_clamp, cfg_.bias_clamp);
}

void SpecBudgetPlanner::observe_row_calibration(const double* raw_logits,
                                                int32_t draft_len,
                                                int32_t accepted_drafts) {
  if (raw_logits == nullptr || draft_len <= 0) {
    return;
  }
  const int32_t clamped_acc = std::clamp(accepted_drafts, 0, draft_len);
  for (int32_t j = 0; j < clamped_acc; ++j) {
    update_calibration(j, raw_logits[j], 1.0);
  }
  if (clamped_acc < draft_len) {
    update_calibration(clamped_acc, raw_logits[clamped_acc], 0.0);
  }
}

double SpecBudgetPlanner::tier_cost(int32_t total_tokens,
                                    int32_t* out_tier_tokens) const {
  if (cost_table_.empty() || total_tokens <= 0) {
    if (out_tier_tokens != nullptr) {
      *out_tier_tokens = 0;
    }
    return std::numeric_limits<double>::infinity();
  }
  auto it = std::lower_bound(
      cost_table_.begin(), cost_table_.end(), total_tokens,
      [](const TierCost& tc, int32_t q) { return tc.max_tokens < q; });
  if (it != cost_table_.end()) {
    if (out_tier_tokens != nullptr) {
      *out_tier_tokens = it->max_tokens;
    }
    return it->step_ms;
  }
  if (!cfg_.allow_extrapolate) {
    if (out_tier_tokens != nullptr) {
      *out_tier_tokens = 0;
    }
    return std::numeric_limits<double>::infinity();
  }
  const TierCost& last = cost_table_.back();
  if (out_tier_tokens != nullptr) {
    *out_tier_tokens = total_tokens;
  }
  if (cost_table_.size() >= 2) {
    const TierCost& prev = cost_table_[cost_table_.size() - 2];
    const double dq = static_cast<double>(last.max_tokens - prev.max_tokens);
    const double slope =
        dq > 0.0 ? std::max(0.0, (last.step_ms - prev.step_ms) / dq) : 0.0;
    return last.step_ms +
           slope * static_cast<double>(total_tokens - last.max_tokens);
  }
  return last.step_ms *
         (static_cast<double>(total_tokens) / static_cast<double>(last.max_tokens));
}

PlanResult SpecBudgetPlanner::plan(int32_t batch_size, const double* conf_logits,
                                   int32_t stride, const int32_t* row_max_k,
                                   SpecGovernor* gov) const {
  PlanResult result;
  if (batch_size <= 0) {
    return result;
  }
  result.spec_k.assign(static_cast<size_t>(batch_size), 0);

  int32_t base_tier = 0;
  const double base_ms = tier_cost(batch_size, &base_tier);
  result.chosen_tier_tokens = base_tier;
  result.expected_tokens = static_cast<double>(batch_size);
  if (std::isfinite(base_ms) && base_ms > 0.0) {
    result.baseline_rate = static_cast<double>(batch_size) / base_ms;
    result.expected_rate = result.baseline_rate;
  }

  if (gov != nullptr && !gov->allow_spec()) {
    result.governor_blocked = true;
    return result;
  }

  if (cfg_.max_k <= 0 || conf_logits == nullptr || stride <= 0 ||
      cost_table_.empty() || !std::isfinite(base_ms)) {
    return result;
  }

  // A local candidate list keeps plan() const and pure: two threads may plan on one
  // planner at once (a shared mutable scratch raced, PR #1418 audit).
  std::vector<Candidate> scratch;
  scratch.reserve(static_cast<size_t>(std::max<int32_t>(batch_size, 0)) *
                  static_cast<size_t>(std::max<int32_t>(0, std::min(cfg_.max_k, stride))));
  for (int32_t i = 0; i < batch_size; ++i) {
    int32_t cap = std::min(cfg_.max_k, stride);
    if (row_max_k != nullptr) {
      cap = std::min(cap, std::max<int32_t>(0, row_max_k[i]));
    }
    const double* row_ptr = conf_logits + static_cast<size_t>(i) * static_cast<size_t>(stride);
    double surv = 1.0;
    for (int32_t j = 0; j < cap; ++j) {
      surv *= calibrate(j, row_ptr[j]);
      scratch.push_back(Candidate{surv, j, i});
    }
  }

  if (scratch.empty()) {
    return result;
  }

  // Sort globally by (survival DESC, draft_pos ASC, row ASC).
  // Because survival S_ij is monotone non-increasing along draft_pos j for
  // every row i, this tie-break guarantees that every top-m prefix forms a
  // valid contiguous prefix [0 .. k_i - 1] in every row and strictly maximizes
  // sum_{i, j < k_i} S_ij for each fixed total draft count m = sum_i k_i.
  std::sort(scratch.begin(), scratch.end(),
            [](const Candidate& lhs, const Candidate& rhs) {
              if (lhs.survival != rhs.survival) {
                return lhs.survival > rhs.survival;
              }
              if (lhs.draft_pos != rhs.draft_pos) {
                return lhs.draft_pos < rhs.draft_pos;
              }
              return lhs.row < rhs.row;
            });

  int32_t best_m = 0;
  int32_t best_tier = base_tier;
  double best_exp_tokens = static_cast<double>(batch_size);
  double best_rate = result.baseline_rate;
  const double threshold =
      result.baseline_rate * (1.0 + std::max(0.0, cfg_.min_gain_margin));

  double prefix_sum = 0.0;
  const int32_t max_m = static_cast<int32_t>(scratch.size());
  for (int32_t m = 1; m <= max_m; ++m) {
    prefix_sum += scratch[static_cast<size_t>(m - 1)].survival;
    int32_t tier_toks = 0;
    const double t_ms = tier_cost(batch_size + m, &tier_toks);
    if (!std::isfinite(t_ms) || !(t_ms > 0.0)) {
      break;
    }
    const double exp_toks = static_cast<double>(batch_size) + prefix_sum;
    const double rate = exp_toks / t_ms;
    // Compare against margin-adjusted baseline when leaving m == 0.
    const double required = (best_m == 0) ? threshold : best_rate;
    if (rate > required) {
      best_m = m;
      best_tier = tier_toks;
      best_exp_tokens = exp_toks;
      best_rate = rate;
    }
  }

  for (int32_t idx = 0; idx < best_m; ++idx) {
    const Candidate& c = scratch[static_cast<size_t>(idx)];
    result.spec_k[static_cast<size_t>(c.row)] =
        std::max(result.spec_k[static_cast<size_t>(c.row)], c.draft_pos + 1);
  }
  result.total_drafts = best_m;
  result.chosen_tier_tokens = best_tier;
  result.expected_tokens = best_exp_tokens;
  result.expected_rate = best_rate;
  return result;
}

PlanResult SpecBudgetPlanner::plan(
    const std::vector<std::vector<double>>& row_logits,
    const std::vector<int32_t>& row_max_k,
    SpecGovernor* gov) const {
  const int32_t bsz = static_cast<int32_t>(row_logits.size());
  if (bsz == 0) {
    return PlanResult{};
  }
  int32_t stride = 0;
  for (const auto& r : row_logits) {
    stride = std::max(stride, static_cast<int32_t>(r.size()));
  }
  if (stride == 0) {
    return plan(bsz, nullptr, 0, nullptr, gov);
  }
  std::vector<double> flat(static_cast<size_t>(bsz) * static_cast<size_t>(stride), 0.0);
  std::vector<int32_t> caps(static_cast<size_t>(bsz), 0);
  for (int32_t i = 0; i < bsz; ++i) {
    const auto& r = row_logits[static_cast<size_t>(i)];
    std::copy(r.begin(), r.end(),
              flat.begin() + static_cast<ptrdiff_t>(i) * stride);
    int32_t cap = static_cast<int32_t>(r.size());
    if (static_cast<size_t>(i) < row_max_k.size()) {
      cap = std::min(cap, std::max<int32_t>(0, row_max_k[static_cast<size_t>(i)]));
    }
    caps[static_cast<size_t>(i)] = cap;
  }
  return plan(bsz, flat.data(), stride, caps.data(), gov);
}

}  // namespace tnd::core
