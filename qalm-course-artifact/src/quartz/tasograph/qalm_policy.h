#pragma once

#include "substitution.h"
#include "tasograph.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <queue>
#include <random>
#include <set>

namespace quartz {

// No executable expressions, external callbacks, or circuit text enter a
// policy. The Python interface compiles strict JSON to this small numeric wire
// format.
struct QalmPolicy {
  int kind = 0;  // DefaultPolicy=0, RandomPolicy=1, StallPolicy=2
  double stall_s = 2, stop_after_stall_s = 0;
  size_t max_k = 8, max_pool = 5, max_branch = 5, exploit_every = 1;
  bool restart_on_empty = false;
  double gate_weight = 1, cx_weight = 0, depth_weight = 0;
  double age_weight = 0, gain_weight = 0, random_weight = 0;
  double reducing_weight = 1, neutral_weight = 1, growing_weight = 1;
  double cx_site_weight = 1, growth = .05;
  static QalmPolicy load(const std::string &path);
  bool legacy() const { return kind == 0; }
};

struct QalmQueueEntry {
  std::shared_ptr<Graph> graph;
  double score;
  uint64_t insertion;
};
struct QalmQueueCompare {
  bool legacy = true;
  bool operator()(const QalmQueueEntry &a, const QalmQueueEntry &b) const {
    // Keep the artifact's equal-cost heap behavior for DefaultPolicy. New
    // policies use FIFO insertion order to break equal finite scores.
    return a.score != b.score ? a.score > b.score
                              : !legacy && a.insertion > b.insertion;
  }
};

class QalmRuntime;
class QalmCandidateQueue {
 public:
  QalmCandidateQueue(std::function<float(Graph *)> cost, QalmRuntime *runtime);
  void push(const std::shared_ptr<Graph> &graph);
  void pop() { heap_.pop(); }
  std::shared_ptr<Graph> top() const { return heap_.top().graph; }
  size_t size() const { return heap_.size(); }
  bool empty() const { return heap_.empty(); }
  void shrink(size_t keep);

 private:
  std::function<float(Graph *)> cost_;
  QalmRuntime *runtime_;
  uint64_t insertion_ = 0;
  std::priority_queue<QalmQueueEntry, std::vector<QalmQueueEntry>,
                      QalmQueueCompare>
      heap_;
};

// Pass state is replaced on each begin_pass call. Its queue, visited hashes and
// search RNG reset together, matching the artifact's advancing-k behavior.
struct QalmSearchState {
  struct RewriteAttempt {
    std::shared_ptr<Graph> graph;
    int rule, site;
  };
  QalmCandidateQueue candidates;
  std::set<size_t> visited;
  std::shared_ptr<Graph> incumbent;
  float incumbent_cost;
  std::mt19937 rng;
  size_t rounds = 0, pushes = 0, duplicates = 0, reseeds = 0;
  size_t rounds_since_reduction = 0;
  int invocations = 0;
  QalmRuntime *runtime;
  QalmSearchState(Graph *initial, std::function<float(Graph *)> cost,
                  QalmRuntime *runtime, unsigned seed, size_t k);
  std::vector<std::shared_ptr<Graph>> select_candidates(size_t limit);
  RewriteAttempt branch_or_walk(const std::shared_ptr<Graph> &graph,
                                const std::vector<GraphXfer *> &rules,
                                const std::vector<Op> &sites);
  std::shared_ptr<Graph> exploit(const std::shared_ptr<Graph> &graph,
                                 bool two_way);
  bool commit(const std::shared_ptr<Graph> &graph, float cost,
              const char *phase);
};

// One persistent run: the single deadline, scored incumbent, policy RNG,
// scheduling state, counters and pass state live here. No Python phase worker
// is needed: every decision is interpreted locally in the C++ core.
class QalmRuntime {
 public:
  using Clock = std::chrono::steady_clock;
  static thread_local QalmRuntime *active;
  QalmPolicy policy;
  Clock::time_point start;
  double budget_s, last_progress_s = 0, last_schedule_s = 0;
  size_t pool = 0, branch = 0, k = 0, escalations = 0, pass_count = 0;
  size_t late_operations = 0, rejected = 0, checkpoints = 0;
  bool stopped = false;
  std::unique_ptr<QalmSearchState> search;
  std::shared_ptr<Graph> incumbent;
  float incumbent_cost;
  // Queue randomization uses policy_rng; rewrite selection uses the pass RNG.
  // Keeping the streams separate preserves DefaultPolicy's rewrite draw order.
  std::mt19937 policy_rng;
  QalmRuntime(QalmPolicy config, const std::string &directory,
              const std::shared_ptr<Graph> &initial,
              std::function<float(Graph *)> objective, double budget,
              unsigned seed);
  ~QalmRuntime();
  double elapsed() const;
  bool expired() const { return elapsed() >= budget_s; }
  bool operation_allowed(const char *operation);
  void observe(const std::shared_ptr<Graph> &graph, const char *phase);
  void schedule(size_t round, size_t queue_size, size_t &next_k);
  bool accepts(float candidate_cost, double bound);
  std::pair<int, int> select_action(const std::vector<GraphXfer *> &rules,
                                    const std::vector<Op> &sites,
                                    std::mt19937 &rng);
  QalmSearchState &begin_pass(Graph *initial, unsigned seed, size_t pass_k,
                              size_t initial_pool, size_t initial_branch);
  void event(const char *name, const std::string &fields = "");
  static void checkpoint(const std::shared_ptr<Graph> &graph,
                         const char *phase) {
    if (active)
      active->observe(graph, phase);
  }

 private:
  std::filesystem::path directory_;
  std::ofstream events_, snapshots_;
  std::function<float(Graph *)> objective_;
  size_t schedule_turn_ = 0;
  const void *rules_key_ = nullptr;
  size_t rules_count_ = 0;
  std::discrete_distribution<int> rule_distribution_;
  void save(const std::shared_ptr<Graph> &graph, const char *phase,
            bool initial);
};

}  // namespace quartz
