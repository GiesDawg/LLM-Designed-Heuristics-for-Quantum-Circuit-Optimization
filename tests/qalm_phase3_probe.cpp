// Engine integration assertions; use ordinary exceptions in Release builds.
#include "quartz/tasograph/qalm_policy.h"
#include <iostream>
#include <stdexcept>

using namespace quartz;
static void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  try {
    ParamInfo params;
    Context ctx({GateType::input_qubit, GateType::input_param, GateType::cx,
                 GateType::h, GateType::rz, GateType::x, GateType::rx,
                 GateType::ry, GateType::add},
                3, &params);
    EquivalenceSet eqs;
    require(eqs.load_json(&ctx, argv[2], false), "ECC load");
    auto rules = GraphXfer::get_all_xfers_from_eqs(&ctx, eqs);
    auto graph = Graph::from_qasm_file(&ctx, argv[1]);
    require(bool(graph), "input load");
    std::string mode = argv[3];
    auto objective = [](Graph *g) { return g->total_cost(); };
    std::unique_ptr<QalmRuntime> runtime;
    if (mode != "legacy") {
      QalmPolicy p;
      if (mode == "random" || mode == "decisions" ||
          mode == "decisions_other" || mode == "deferred" ||
          mode == "restart") {
        p.kind = 1;
        p.gate_weight = 0;
        p.random_weight = 1;
        p.reducing_weight = 3;
        p.cx_site_weight = 2;
      }
      if (mode == "deferred")
        p.exploit_every = 2;
      if (mode == "restart")
        p.restart_on_empty = true;
      if (mode == "schedule" || mode == "priority")
        p.kind = 2;
      runtime =
          std::make_unique<QalmRuntime>(p, argv[4], graph, objective, 30, 7);
    }
    if (mode == "schedule") {
      // Move the shared clock back to trigger stalls without sleeping. The
      // assertions check both escalation order and retention of pass state.
      runtime->policy.max_pool = 2;
      runtime->policy.max_branch = 4;
      runtime->policy.max_k = 4;
      auto &state = runtime->begin_pass(graph.get(), 7, 3, 1, 3);
      size_t k = 3;
      runtime->start -= std::chrono::seconds(3);
      runtime->schedule(1, 1, k);
      require(runtime->pool == 2 && runtime->branch == 3 && k == 3,
              "pool escalation");
      runtime->start -= std::chrono::seconds(3);
      runtime->schedule(2, 1, k);
      require(runtime->pool == 2 && runtime->branch == 4 && k == 3,
              "branch escalation");
      runtime->start -= std::chrono::seconds(3);
      runtime->schedule(3, 1, k);
      require(k == 4, "k escalation");
      runtime->start -= std::chrono::seconds(3);
      runtime->schedule(4, 1, k);
      require(runtime->pool == 2 && runtime->branch == 4 && k == 4 &&
                  runtime->escalations == 3,
              "schedule caps");
      require(&state == runtime->search.get(), "schedule reset search state");
      const auto reset_time = runtime->elapsed();
      runtime->last_progress_s = reset_time;
      runtime->schedule(4, 1, k);
      require(runtime->escalations == 3, "gain must reset stall interval");
      require(!runtime->accepts(106, 105) && runtime->accepts(105, 105),
              "resource bound");
      runtime->policy.growth = 0;
      require(!runtime->accepts(101, 105) && runtime->accepts(100, 105),
              "acceptance tightening");
      runtime->policy.stop_after_stall_s = .01;
      runtime->last_progress_s -= 1;
      runtime->schedule(5, 1, k);
      require(runtime->stopped, "stall stop");
    } else if (mode == "priority") {
      // Equal scores exercise FIFO ties; reversed priorities then confirm that
      // queue order cannot override the objective used for the incumbent.
      runtime->policy.gate_weight = 0;
      auto first = std::make_shared<Graph>(*graph),
           second = std::make_shared<Graph>(*graph);
      QalmCandidateQueue queue(objective, runtime.get());
      queue.push(first);
      queue.push(second);
      require(queue.top() == first, "deterministic FIFO tie break");
      queue.shrink(1);
      require(queue.top() == first && queue.size() == 1, "stable queue shrink");
      require(runtime->incumbent == graph,
              "priority changed objective incumbent");
      auto empty = Graph::from_qasm_str(
          &ctx, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\n");
      runtime->policy.gate_weight = -1;
      QalmCandidateQueue reverse(objective, runtime.get());
      reverse.push(empty);
      reverse.push(graph);
      require(reverse.top() == graph,
              "custom priority must select larger graph");
      auto &state = runtime->begin_pass(graph.get(), 7, 3, 1, 3);
      require(state.commit(empty, 0, "priority_test") &&
                  runtime->incumbent_cost == 0,
              "objective must still prefer fewer gates");
    } else if (mode == "decisions" || mode == "decisions_other") {
      auto &state = runtime->begin_pass(
          graph.get(), mode == "decisions_other" ? 8 : 7, 3, 1, 3);
      std::vector<Op> sites;
      graph->topology_order_ops(sites);
      require(runtime->select_action({}, sites, state.rng) ==
                  std::make_pair(-1, -1),
              "empty rules");
      require(runtime->select_action(rules, {}, state.rng) ==
                  std::make_pair(-1, -1),
              "empty sites");
      for (int i = 0; i < 100; ++i) {
        auto action = runtime->select_action(rules, sites, state.rng);
        require(action.first >= 0 && action.first < (int)rules.size() &&
                    action.second >= 0 && action.second < (int)sites.size(),
                "action bounds");
        std::cout << "ACTION " << action.first << ' ' << action.second << '\n';
      }
    } else if (mode == "late_roqc") {
      // The real serialization + Rust + parse operation takes longer than this
      // residual interval. Confirm its *post* check discards the late graph.
      runtime->budget_s = .0001;
      runtime->start = QalmRuntime::Clock::now();
      auto result = graph->roqc_checked();
      require(!result && runtime->late_operations > 0, "late ROQC accepted");
      require(runtime->incumbent == graph && runtime->checkpoints == 1,
              "late incumbent changed");
      auto after = std::make_shared<Graph>(*graph);
      runtime->observe(after, "late");
      require(runtime->checkpoints == 1, "late checkpoint committed");
    } else {
      auto selected_rules = rules;
      if (mode == "no_rules")
        selected_rules.clear();
      if (mode == "inapplicable") {
        selected_rules.clear();
        for (auto rule : rules) {
          if (rule->srcOps.size() == 2 && rule->dstOps.empty() &&
              rule->srcOps.front()->type == GateType::cx) {
            selected_rules.push_back(rule);
            break;
          }
        }
        require(selected_rules.size() == 1, "missing cancellation rule");
      }
      auto start = runtime ? runtime->start : QalmRuntime::Clock::now();
      graph = graph->optimize_qalm(selected_rules, graph->total_cost() * 1.05,
                                   "probe", "", false, nullptr, 30, "", false,
                                   start, 1, 3, 3, 1.5, false, true, false,
                                   false, 7, true);
      if (runtime)
        graph = runtime->incumbent;
    }
    if (runtime)
      runtime->event("finish");
    std::cout << graph->to_qasm();
    for (auto rule : rules)
      delete rule;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
