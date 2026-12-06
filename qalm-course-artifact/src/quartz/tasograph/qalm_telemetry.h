#pragma once

// Optional, observational Phase 1 telemetry. No RNG draws or policy decisions.
// Set QALM_TELEMETRY to an append-only JSONL path; unset it for normal runs.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace quartz {

class QalmTelemetry {
 public:
  using Clock = std::chrono::steady_clock;
  inline static thread_local QalmTelemetry *active = nullptr;
  const char *phase;
  size_t k, round = 0, attempted = 0, applicable = 0, accepted = 0;
  size_t duplicates = 0, bound_rejected = 0, queue_peak = 0, queue_final = 0;
  size_t roqc_calls = 0, roqc_valid = 0, improvements = 0;
  double rewrite_s = 0, roqc_s = 0, roqc_gate_delta = 0;
  bool enabled = false;

  QalmTelemetry(const char *name, size_t depth, Clock::time_point origin)
      : phase(name), k(depth), origin_(origin), previous_(active) {
    const char *path = std::getenv("QALM_TELEMETRY");
    if (path && *path) {
      out_.open(path, std::ios::app);
      if (!out_)
        throw std::runtime_error("Cannot open QALM_TELEMETRY output");
      enabled = true;
      began_ = Clock::now();
      out_ << std::setprecision(12);
      // Scoped active pointers let rewrite/ROQC helpers report into this phase
      // without threading telemetry parameters through the graph API.
      active = this;
      event("phase_start");
      out_ << "}\n";
    }
  }

  ~QalmTelemetry() {
    if (enabled) {
      const double wall =
          std::chrono::duration<double>(Clock::now() - began_).count();
      event("phase_end");
      out_ << ",\"wall_s\":" << wall << ",\"rewrite_s\":" << rewrite_s
           << ",\"roqc_s\":" << roqc_s
           << ",\"other_s\":" << std::max(0.0, wall - rewrite_s - roqc_s)
           << ",\"attempted\":" << attempted << ",\"applicable\":" << applicable
           << ",\"accepted_rewrites\":" << accepted
           << ",\"duplicates\":" << duplicates
           << ",\"bound_rejected\":" << bound_rejected
           << ",\"queue_peak\":" << queue_peak
           << ",\"queue_final\":" << queue_final
           << ",\"roqc_calls\":" << roqc_calls
           << ",\"roqc_valid\":" << roqc_valid
           << ",\"roqc_gate_delta\":" << roqc_gate_delta
           << ",\"improvements\":" << improvements << "}\n";
      active = previous_;
    }
  }

  void queue(size_t size) {
    if (!enabled)
      return;
    queue_final = size;
    queue_peak = std::max(queue_peak, size);
  }
  void accept(size_t count) {
    if (enabled)
      accepted += count;
  }
  void improve(double cost, int cx) {
    if (!enabled)
      return;
    ++improvements;
    event("improvement");
    out_ << ",\"cost\":" << cost << ",\"cx\":" << cx << "}\n";
  }
  // A bounded trace of the first search round in each pass, not every attempt.
  void trace(const char *kind, double before, double after, long rule = -1,
             long site = -1) {
    if (!enabled || round != 1)
      return;
    event(kind);
    out_ << ",\"before\":" << before << ",\"after\":" << after
         << ",\"rule_index\":" << rule << ",\"site_index\":" << site << "}\n";
  }

 private:
  Clock::time_point origin_, began_;
  QalmTelemetry *previous_;
  std::ofstream out_;
  void event(const char *kind) {
    out_ << "{\"schema_version\":1,\"event\":\"" << kind << "\",\"phase\":\""
         << phase << "\",\"k\":" << k << ",\"round\":" << round
         << ",\"elapsed_s\":"
         << std::chrono::duration<double>(Clock::now() - origin_).count();
  }
};

// Scope-based timing includes early returns, including failed rewrite matches.
// valid() records applicability/parsing success; it does not prove equivalence.
class QalmOperationTimer {
 public:
  explicit QalmOperationTimer(bool roqc)
      : telemetry_(QalmTelemetry::active), roqc_(roqc) {
    if (telemetry_) {
      started_ = QalmTelemetry::Clock::now();
      if (roqc_)
        ++telemetry_->roqc_calls;
      else
        ++telemetry_->attempted;
    }
  }
  ~QalmOperationTimer() {
    if (telemetry_) {
      double seconds =
          std::chrono::duration<double>(QalmTelemetry::Clock::now() - started_)
              .count();
      if (roqc_)
        telemetry_->roqc_s += seconds;
      else
        telemetry_->rewrite_s += seconds;
    }
  }
  void valid(double gate_delta = 0) {
    if (!telemetry_)
      return;
    if (roqc_) {
      ++telemetry_->roqc_valid;
      telemetry_->roqc_gate_delta += gate_delta;
    } else
      ++telemetry_->applicable;
  }

 private:
  QalmTelemetry *telemetry_;
  bool roqc_;
  QalmTelemetry::Clock::time_point started_;
};

}  // namespace quartz
