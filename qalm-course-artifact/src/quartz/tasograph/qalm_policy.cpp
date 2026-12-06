#include "qalm_policy.h"
#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

namespace quartz {
thread_local QalmRuntime *QalmRuntime::active = nullptr;

QalmPolicy QalmPolicy::load(const std::string &path) {
  // Revalidate the Python-compiled numeric format at the native boundary.
  // Erasing each consumed field also makes unknown or missing fields an error.
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open policy");
  QalmPolicy p;
  std::map<std::string, double> v;
  std::string key, token;
  while (in >> key) {
    if (!(in >> token))
      throw std::runtime_error("missing policy value");
    size_t consumed = 0;
    double value = std::stod(token, &consumed);
    if (consumed != token.size() || !std::isfinite(value) ||
        !v.emplace(key, value).second)
      throw std::runtime_error("invalid/duplicate policy field: " + key);
  }
  auto number = [&](const char *name, double low, double high,
                    bool integer = false) {
    auto found = v.find(name);
    if (found == v.end())
      throw std::runtime_error(std::string("missing policy field: ") + name);
    double x = found->second;
    v.erase(found);
    if (x < low || x > high || (integer && x != std::floor(x)))
      throw std::runtime_error(std::string("policy field out of bounds: ") +
                               name);
    return x;
  };
  number("version", 1, 1, true);
  p.kind = number("kind", 0, 2, true);
  p.stall_s = number("stall_s", .001, 300);
  p.stop_after_stall_s = number("stop_after_stall_s", 0, 3600);
  p.max_k = number("max_k", 1, 32, true);
  p.max_pool = number("max_pool", 1, 5, true);
  p.max_branch = number("max_branch", 1, 5, true);
  p.exploit_every = number("exploit_every", 1, 8, true);
  p.restart_on_empty = number("restart_on_empty", 0, 1, true);
  p.gate_weight = number("gate_weight", -10, 10);
  p.cx_weight = number("cx_weight", -10, 10);
  p.depth_weight = number("depth_weight", -10, 10);
  p.age_weight = number("age_weight", -10, 10);
  p.gain_weight = number("gain_weight", -10, 10);
  p.random_weight = number("random_weight", 0, 10);
  p.reducing_weight = number("reducing_weight", .01, 100);
  p.neutral_weight = number("neutral_weight", .01, 100);
  p.growing_weight = number("growing_weight", .01, 100);
  p.cx_site_weight = number("cx_site_weight", .01, 100);
  p.growth = number("growth", 0, .05);
  if (!v.empty())
    throw std::runtime_error("unknown policy field: " + v.begin()->first);
  // A DefaultPolicy is immutable, including disabled schedule controls.
  if (p.legacy() &&
      (p.stall_s != 2 || p.max_k != 8 || p.max_pool != 5 || p.max_branch != 5 ||
       p.exploit_every != 1 || p.restart_on_empty || p.gate_weight != 1 ||
       p.cx_weight || p.depth_weight || p.age_weight || p.gain_weight ||
       p.random_weight || p.reducing_weight != 1 || p.neutral_weight != 1 ||
       p.growing_weight != 1 || p.cx_site_weight != 1 || p.growth != .05 ||
       p.stop_after_stall_s))
    throw std::runtime_error("DefaultPolicy decisions are immutable");
  return p;
}

QalmCandidateQueue::QalmCandidateQueue(std::function<float(Graph *)> cost,
                                       QalmRuntime *runtime)
    : cost_(std::move(cost)), runtime_(runtime),
      heap_(QalmQueueCompare{!runtime || runtime->policy.legacy()}) {}

void QalmCandidateQueue::push(const std::shared_ptr<Graph> &graph) {
  // Priority chooses which graph to expand; objective cost still decides which
  // graph is the incumbent. Store each score once, when its entry is inserted.
  double score = cost_(graph.get());
  if (runtime_ && !runtime_->policy.legacy()) {
    const auto &p = runtime_->policy;
    const double gates = graph->gate_count();
    score = p.gate_weight * gates;
    if (p.cx_weight)
      score += p.cx_weight * graph->specific_gate_count(GateType::cx);
    if (p.depth_weight)
      score += p.depth_weight * graph->circuit_depth();
    // Relative age ordering is unchanged as all entries age at the same rate.
    score += p.age_weight * static_cast<double>(insertion_);
    score -= p.gain_weight * (runtime_->incumbent_cost - cost_(graph.get()));
    if (p.random_weight)
      score += p.random_weight *
               std::generate_canonical<double, 32>(runtime_->policy_rng);
  }
  if (!std::isfinite(score))
    throw std::runtime_error("nonfinite candidate score");
  heap_.push({graph, score, insertion_++});
}

void QalmCandidateQueue::shrink(size_t keep) {
  decltype(heap_) retained(
      QalmQueueCompare{!runtime_ || runtime_->policy.legacy()});
  while (!heap_.empty()) {
    if (retained.size() < keep)
      retained.push(heap_.top());
    heap_.pop();
  }
  heap_.swap(retained);
}

QalmSearchState::QalmSearchState(Graph *initial,
                                 std::function<float(Graph *)> cost,
                                 QalmRuntime *runtime, unsigned seed, size_t k)
    : candidates(cost, runtime), incumbent(std::make_shared<Graph>(*initial)),
      incumbent_cost(cost(initial)), runtime(runtime) {
  std::default_random_engine legacy;
  std::seed_seq sequence{seed == 0 ? static_cast<unsigned>(legacy()) : seed,
                         static_cast<unsigned>(k)};
  rng.seed(sequence);
  candidates.push(incumbent);
  visited.insert(initial->hash_exact());
}

std::vector<std::shared_ptr<Graph>>
QalmSearchState::select_candidates(size_t limit) {
  std::vector<std::shared_ptr<Graph>> result;
  while (result.size() < limit && !candidates.empty()) {
    result.push_back(candidates.top());
    candidates.pop();
  }
  return result;
}

QalmSearchState::RewriteAttempt
QalmSearchState::branch_or_walk(const std::shared_ptr<Graph> &graph,
                                const std::vector<GraphXfer *> &rules,
                                const std::vector<Op> &sites) {
  if (rules.empty() || sites.empty())
    return {nullptr, -1, -1};
  int rule, site;
  if (runtime) {
    auto action = runtime->select_action(rules, sites, rng);
    rule = action.first;
    site = action.second;
  } else {
    rule = std::uniform_int_distribution<>(0, rules.size() - 1)(rng);
    site = std::uniform_int_distribution<>(0, sites.size() - 1)(rng);
  }
  if (rule < 0 || rule >= (int)rules.size() || site < 0 ||
      site >= (int)sites.size())
    throw std::runtime_error("invalid policy action");
  ++invocations;
  return {graph->apply_xfer(rules[rule], sites[site],
                            graph->context->has_parameterized_gate()),
          rule, site};
}

std::shared_ptr<Graph>
QalmSearchState::exploit(const std::shared_ptr<Graph> &graph, bool two_way) {
  return graph->roqc_checked(two_way);
}

bool QalmSearchState::commit(const std::shared_ptr<Graph> &graph, float cost,
                             const char *phase) {
  if (cost >= incumbent_cost)
    return false;
  if (runtime) {
    // Snapshot publication can cross the deadline. Advance the pass incumbent
    // only if the runtime retained a committed result at least this good.
    runtime->observe(graph, phase);
    if (runtime->incumbent_cost > cost)
      return false;
  }
  incumbent_cost = cost;
  incumbent = graph;
  return true;
}

QalmRuntime::QalmRuntime(QalmPolicy config, const std::string &directory,
                         const std::shared_ptr<Graph> &initial,
                         std::function<float(Graph *)> objective, double budget,
                         unsigned seed)
    : policy(config), budget_s(budget), incumbent(initial),
      incumbent_cost(objective(initial.get())), policy_rng(seed),
      directory_(directory), objective_(std::move(objective)) {
  if (active)
    throw std::runtime_error("nested policy runtime");
  if (!std::isfinite(budget) || budget <= 0)
    throw std::runtime_error("invalid deadline");
  if (!std::filesystem::is_directory(directory_))
    throw std::runtime_error("missing checkpoint directory");
  events_.open(directory_ / "policy_events.jsonl");
  snapshots_.open(directory_ / "checkpoints.jsonl");
  if (!events_ || !snapshots_)
    throw std::runtime_error("cannot open policy records");
  events_ << std::setprecision(17);
  snapshots_ << std::setprecision(17);
  // The original input is available before optimization starts. Prepare its
  // immutable fallback checkpoint as setup, then start the single shared clock.
  start = Clock::now();
  save(initial, "input", true);
  start = Clock::now();
  event("init", "\"policy_kind\":" + std::to_string(policy.kind));
  active = this;
}

QalmRuntime::~QalmRuntime() { active = nullptr; }

double QalmRuntime::elapsed() const {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void QalmRuntime::event(const char *name, const std::string &fields) {
  events_ << "{\"version\":1,\"event\":\"" << name
          << "\",\"elapsed_s\":" << elapsed();
  if (!fields.empty())
    events_ << ',' << fields;
  events_ << "}\n";
  events_.flush();
  if (!events_)
    throw std::runtime_error("cannot write policy event");
}

bool QalmRuntime::operation_allowed(const char *operation) {
  if (!expired())
    return true;
  ++late_operations;
  // Bounded logging even when a greedy loop polls after the deadline.
  if (late_operations <= 8)
    event("deadline", std::string("\"operation\":\"") + operation + "\"");
  return false;
}

void QalmRuntime::save(const std::shared_ptr<Graph> &graph, const char *phase,
                       bool initial) {
  if (!initial && expired())
    return;
  auto text = graph->to_qasm();
  const auto gates = graph->gate_count(),
             cx = graph->specific_gate_count(GateType::cx);
  const auto depth = graph->circuit_depth();
  const auto cost = objective_(graph.get());
  if (!initial && expired()) {
    ++late_operations;
    return;
  }
  auto name = "checkpoint_" + std::to_string(checkpoints) + ".qasm";
  auto temporary = directory_ / (name + ".tmp");
  {
    std::ofstream out(temporary);
    out << text;
    out.close();
    if (!out)
      throw std::runtime_error("cannot write incumbent snapshot");
  }
  // Publish complete QASM first, then append its record as the commit marker.
  // A renamed file without a record is an orphan and the auditor ignores it.
  std::filesystem::rename(temporary, directory_ / name);
  const double completed_s = initial ? 0 : elapsed();
  if (!initial && completed_s >= budget_s) {
    ++late_operations;
    return;
  }
  snapshots_ << "{\"version\":1,\"sequence\":" << checkpoints << ",\"path\":\""
             << name << "\",\"elapsed_s\":" << completed_s
             << ",\"budget_s\":" << budget_s << ",\"objective\":" << cost
             << ",\"total\":" << gates << ",\"cx\":" << cx
             << ",\"depth\":" << depth << ",\"phase\":\"" << phase << "\"}\n";
  snapshots_.flush();
  if (!snapshots_)
    throw std::runtime_error("cannot commit incumbent snapshot");
  ++checkpoints;
  incumbent = graph;
  incumbent_cost = cost;
  last_progress_s = completed_s;
}

void QalmRuntime::observe(const std::shared_ptr<Graph> &graph,
                          const char *phase) {
  if (graph && !expired() && objective_(graph.get()) < incumbent_cost)
    save(graph, phase, false);
}

QalmSearchState &QalmRuntime::begin_pass(Graph *initial, unsigned seed,
                                         size_t pass_k, size_t initial_pool,
                                         size_t initial_branch) {
  if (!pool) {
    pool = initial_pool;
    branch = initial_branch;
  }
  k = policy.legacy() ? pass_k : std::min(pass_k, policy.max_k);
  search =
      std::make_unique<QalmSearchState>(initial, objective_, this, seed, k);
  ++pass_count;
  event("pass_reset", "\"pass\":" + std::to_string(pass_count) +
                          ",\"k\":" + std::to_string(k));
  return *search;
}

void QalmRuntime::schedule(size_t round, size_t queue_size, size_t &next_k) {
  if (policy.legacy())
    return;
  const double now = elapsed();
  if (policy.stop_after_stall_s &&
      now - last_progress_s >= policy.stop_after_stall_s)
    stopped = true;
  if (policy.kind != 2 ||
      now - std::max(last_progress_s, last_schedule_s) < policy.stall_s)
    return;
  // Course idea only: pool -> branches -> k, each capped. Keep artifact engine,
  // RNG and visited rules. Reset stall interval after escalation or progress.
  const auto previous_pool = pool, previous_branch = branch,
             previous_k = next_k;
  for (int attempt = 0; attempt < 3; ++attempt) {
    switch (schedule_turn_++ % 3) {
    case 0:
      if (pool < policy.max_pool) {
        ++pool;
        attempt = 3;
      }
      break;
    case 1:
      if (branch < policy.max_branch) {
        ++branch;
        attempt = 3;
      }
      break;
    case 2:
      if (next_k < policy.max_k) {
        ++next_k;
        attempt = 3;
      }
      break;
    }
  }
  k = next_k;
  last_schedule_s = now;
  if (pool == previous_pool && branch == previous_branch &&
      next_k == previous_k)
    return;
  ++escalations;
  event("schedule", "\"round\":" + std::to_string(round) +
                        ",\"queue\":" + std::to_string(queue_size) +
                        ",\"pool\":" + std::to_string(pool) + ",\"branch\":" +
                        std::to_string(branch) + ",\"k\":" + std::to_string(k));
}

bool QalmRuntime::accepts(float candidate_cost, double bound) {
  if (expired())
    return false;
  // The driver supplies 1.05 * pass-start cost. Recover that starting cost so
  // a policy may tighten the allowed growth without loosening the driver cap.
  const double effective =
      policy.legacy() ? bound : bound / 1.05 * (1 + policy.growth);
  if (!std::isfinite(candidate_cost) || candidate_cost > effective) {
    ++rejected;
    return false;
  }
  return true;
}

std::pair<int, int>
QalmRuntime::select_action(const std::vector<GraphXfer *> &rules,
                           const std::vector<Op> &sites, std::mt19937 &rng) {
  if (rules.empty() || sites.empty())
    return {-1, -1};
  if (policy.legacy() ||
      (policy.reducing_weight == 1 && policy.neutral_weight == 1 &&
       policy.growing_weight == 1 && policy.cx_site_weight == 1)) {
    // Draw in exactly the legacy order; do not consume the policy RNG here.
    int rule = std::uniform_int_distribution<>(0, rules.size() - 1)(rng);
    int site = std::uniform_int_distribution<>(0, sites.size() - 1)(rng);
    return {rule, site};
  }
  if (rules_key_ != rules.data() || rules_count_ != rules.size()) {
    std::vector<double> weights;
    for (auto rule : rules) {
      auto a = rule->srcOps.size(), b = rule->dstOps.size();
      weights.push_back(a > b    ? policy.reducing_weight
                        : a == b ? policy.neutral_weight
                                 : policy.growing_weight);
    }
    rule_distribution_ =
        std::discrete_distribution<int>(weights.begin(), weights.end());
    rules_key_ = rules.data();
    rules_count_ = rules.size();
  }
  int rule = rule_distribution_(rng);
  std::vector<double> weights;
  for (auto site : sites)
    weights.push_back(site.ptr->tp == GateType::cx ? policy.cx_site_weight : 1);
  int site =
      std::discrete_distribution<int>(weights.begin(), weights.end())(rng);
  return {rule, site};
}
}  // namespace quartz
