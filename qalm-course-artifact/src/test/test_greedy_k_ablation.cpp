/**
 * test_greedy_k_ablation.cpp
 *
 * Ablation study binary for greedy_k.
 *
 * Local project extensions to this imported course driver: capability probing,
 * optional QALM_POLICY/QALM_CHECKPOINT_DIR runtime setup, setup-time telemetry,
 * and final output from the committed incumbent. The positional interface and
 * legacy phase order are retained. See docs/LOCAL_SOURCE_CHANGES.md at the
 * project root for the corresponding changes in tasograph.cpp.
 *
 * Arguments:
 *   argv[1]  input QASM file path
 *   argv[2]  circuit name (for logging)
 *   argv[3]  timeout (seconds)
 *   argv[4]  greedy_k  (0..3)
 *             0 = no greedy preprocessing; QALM starts with exploration_steps=1
 *             1 = greedy(k=1) [greedy_optimize_with_roqc], then QALM k=2
 *             2 = greedy(k=1..2), then QALM k=3
 *             3 = greedy(k=1..3), then QALM k=4
 *            In QALM, k is the number of transformations a branch applies
 *            before ROQC, including the pool step.
 *   argv[5]  initial_pool_size   (N_pool for QALM)
 *   argv[6]  exploration_pool_size (N_branch for QALM)
 *   argv[7]  repeat_tolerance
 *   argv[8]  exploration_increase  (0 or 1)
 *   argv[9]  strictly_reducing_rules / no_increase  (0 or 1)
 *   argv[10] only_do_local_transformations  (0 or 1)
 *   argv[11] two_way_rotation_merging  (0 or 1)
 *   argv[12] ECC set path (relative to repo root)
 *   argv[13] (optional) fixed_k — if >0, run QALM with this fixed
 *            exploration depth (no k-advancement).  0 or omitted = advancing.
 *   argv[14] (optional) enqueue_intermediate — 0 to skip enqueuing
 *            intermediate exploration results (only enqueue after ROQC).
 *            1 or omitted = enqueue all (default).
 *   argv[15] (optional) cost_mode — 0 = gate count (default, same as before);
 *            1 = weighted: 1Q gates count 1, 2Q gates count 10.
 *   argv[16] (optional) seed — RNG seed for optimize_qalm. 0 or omitted =
 *            the legacy fixed seed; every k gets its own random stream.
 */

#include "quartz/tasograph/substitution.h"
#include "quartz/tasograph/tasograph.h"
#include "quartz/tasograph/qalm_policy.h"
#include "test/gen_ecc_set.h"
#include "utils/utils.h"

#include <iomanip>

using namespace quartz;

int run(int argc, char **argv) {
  const auto process_setup_start = std::chrono::steady_clock::now();
  // The runner checks this marker before launching a timed-policy experiment.
  // Probe before parsing positional arguments or loading the ECC/input files.
  if (argc == 2 && std::string(argv[1]) == "--capabilities") {
    std::cout << "QALM_POLICY_V1_CHECKPOINT_V1\n";
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--optimizer-capabilities") {
    std::cout << "QALM_OPTIMIZERS_V1\n";
    return 0;
  }
  std::vector<char *> positional;
  const auto optimizer_config =
      SearchOptimizerConfig::from_cli(argc, argv, positional);
  if (argc < 13)
    throw std::runtime_error("expected optimizer arguments");

  std::string input_fn = std::string(argv[1]);
  std::string circuit_name = std::string(argv[2]);
  std::size_t timeout = std::stoi(argv[3]);
  int greedy_k = std::stoi(argv[4]);
  std::size_t initial_pool_size = std::stoi(argv[5]);
  std::size_t exploration_pool_size = std::stoi(argv[6]);
  float repeat_tolerance = std::stof(argv[7]);
  bool exploration_increase = std::stoi(argv[8]);
  bool strictly_reducing_rules = std::stoi(argv[9]);
  bool only_do_local_transformations = std::stoi(argv[10]);
  bool two_way_rotation_merging = std::stoi(argv[11]);
  std::string eqset_fn = kQuartzRootPath.string() + "/" + std::string(argv[12]);

  // Optional: fixed exploration k (0 = advancing, >0 = fixed at this depth)
  int fixed_k = 0;
  if (argc >= 14) {
    fixed_k = std::stoi(argv[13]);
  }

  // Optional: enqueue intermediate exploration results (default true)
  bool enqueue_intermediate = true;
  if (argc >= 15) {
    enqueue_intermediate = std::stoi(argv[14]);
  }

  // Optional: cost mode (0 = gate count, 1 = weighted 1Q + 10*2Q)
  int cost_mode = 0;
  if (argc >= 16) {
    cost_mode = std::stoi(argv[15]);
  }
  // Optional: RNG seed for optimize_qalm (0 = legacy fixed seed)
  unsigned seed = 0;
  if (argc >= 17) {
    seed = (unsigned)std::stoul(argv[16]);
  }
  std::cout << "Seed: " << seed << std::endl;
  std::cout << "Optimizer: " << optimizer_config.optimizer << '\n';
  std::cout << "Optimizer parameters:";
  for (const auto &[name, value] : optimizer_config.effective_parameters())
    std::cout << ' ' << name << '=' << std::setprecision(17) << value;
  std::cout << std::endl;

  std::function<float(Graph *)> cost_function =
      (cost_mode == 1) ? std::function<float(Graph *)>(
                             [](Graph *g) { return g->weighted_2q_cost(); })
                       : std::function<float(Graph *)>(
                             [](Graph *g) { return g->total_cost(); });

  // QALM starts exploration at greedy_k+1 (unless fixed_k overrides)
  std::size_t exploration_steps = (std::size_t)(greedy_k + 1);

  ParamInfo param_info;
  Context ctx({GateType::input_qubit, GateType::input_param, GateType::cx,
               GateType::h, GateType::rz, GateType::x, GateType::rx,
               GateType::ry, GateType::add},
              /*num_qubits=*/3, &param_info);

  EquivalenceSet eqs;
  if (!eqs.load_json(&ctx, eqset_fn, /*from_verifier=*/false)) {
    gen_ecc_set(
        {GateType::rz, GateType::h, GateType::cx, GateType::x, GateType::add},
        kQuartzRootPath.string() + "/eccset/Nam_5_3_", true, false, 3, 2, 5);
    if (!eqs.load_json(&ctx, eqset_fn, /*from_verifier=*/false)) {
      std::cout << "Failed to load equivalence file." << std::endl;
      assert(false);
    }
  }

  // Build xfers
  std::vector<GraphXfer *> xfers;
  if (strictly_reducing_rules) {
    auto eccs = eqs.get_all_equivalence_sets();
    for (const auto &ecc : eccs) {
      const int ecc_size = (int)ecc.size();
      std::vector<Graph> graphs;
      std::vector<int> graph_cost;
      graphs.reserve(ecc_size);
      graph_cost.reserve(ecc_size);
      for (auto &circuit : ecc) {
        graphs.emplace_back(&ctx, circuit);
        graph_cost.emplace_back(cost_function(&graphs.back()));
      }
      int representative_id =
          (int)(std::min_element(graph_cost.begin(), graph_cost.end()) -
                graph_cost.begin());
      for (int i = 0; i < ecc_size; i++) {
        if (graph_cost[i] != graph_cost[representative_id]) {
          auto xfer = GraphXfer::create_GraphXfer(&ctx, ecc[i],
                                                  ecc[representative_id], true);
          if (xfer != nullptr)
            xfers.push_back(xfer);
        } else if (i != representative_id) {
          auto xfer = GraphXfer::create_GraphXfer(&ctx, ecc[i],
                                                  ecc[representative_id], true);
          if (xfer != nullptr)
            xfers.push_back(xfer);
          xfer = GraphXfer::create_GraphXfer(&ctx, ecc[representative_id],
                                             ecc[i], true);
          if (xfer != nullptr)
            xfers.push_back(xfer);
        }
      }
    }
  } else {
    xfers = GraphXfer::get_all_xfers_from_eqs(&ctx, eqs);
  }
  std::cout << "Number of xfers: " << xfers.size() << std::endl;

  // Load graph
  std::shared_ptr<Graph> graph;
  std::shared_ptr<Graph> g;
  std::unique_ptr<Context> src_ctx;
  std::unique_ptr<Context> union_ctx;
  if (input_fn.find(std::string("nam-benchmarks")) != input_fn.npos) {
    src_ctx = std::make_unique<Context>(
        Context({GateType::h, GateType::ccz, GateType::x, GateType::cx,
                 GateType::input_qubit, GateType::input_param},
                &param_info));
    union_ctx = std::make_unique<Context>(union_contexts(src_ctx.get(), &ctx));
    auto xfer_pair =
        GraphXfer::ccz_cx_rz_xfer(src_ctx.get(), &ctx, union_ctx.get());
    QASMParser qasm_parser(src_ctx.get());
    CircuitSeq *dag = nullptr;
    if (!qasm_parser.load_qasm(input_fn, dag)) {
      std::cout << "Parser failed" << std::endl;
    }
    g = std::make_shared<Graph>(src_ctx.get(), dag);
    graph =
        g->toffoli_flip_greedy(GateType::rz, xfer_pair.first, xfer_pair.second);
  } else {
    graph = Graph::from_qasm_file(&ctx, input_fn);
  }
  assert(graph);

  // Opt in through the environment so the original positional CLI still works.
  // Runtime construction saves the input fallback before starting its clock.
  std::unique_ptr<QalmRuntime> runtime;
  if (const auto policy_file = std::getenv("QALM_POLICY")) {
    const auto directory = std::getenv("QALM_CHECKPOINT_DIR");
    if (!directory)
      throw std::runtime_error("missing QALM_CHECKPOINT_DIR");
    const auto policy = QalmPolicy::load(policy_file);
    if (optimizer_config.optimizer != "qalm" && !policy.legacy())
      throw std::runtime_error("non-QALM optimizers require the default QALM policy");
    runtime =
        std::make_unique<QalmRuntime>(policy, directory,
                                      graph, cost_function, timeout, seed);
    if (runtime->policy.max_pool < initial_pool_size ||
        runtime->policy.max_branch < exploration_pool_size ||
        (!runtime->policy.legacy() &&
         runtime->policy.max_k < (size_t)(fixed_k ? fixed_k : greedy_k + 1)))
      throw std::runtime_error("policy caps below initial settings");
  }
  // Every greedy/search pass receives this same origin; advancing k never
  // grants another timeout. Policy work and improved snapshots use this budget.
  auto start = runtime ? runtime->start : std::chrono::steady_clock::now();
  if (runtime) {
    // Report input/ECC/policy/fallback preparation separately. Publishing this
    // event occurs after start and is charged to the shared optimizer budget.
    const double setup_s =
        std::chrono::duration<double>(start - process_setup_start).count();
    runtime->event("setup", "\"setup_s\":" + std::to_string(setup_s));
  }
  auto elapsed_seconds = [&]() {
    return (double)std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start)
               .count() /
           1000.0;
  };

  // All greedy phases use all xfers (not strictly reducing)
  const auto &greedy_xfers = strictly_reducing_rules
                                 ? GraphXfer::get_all_xfers_from_eqs(&ctx, eqs)
                                 : xfers;

  // Run greedy phases 1 through greedy_k; a phase is skipped once the time is
  // up.
  if (greedy_k >= 1 && elapsed_seconds() < (double)timeout) {
    std::cout << "Running greedy(k=1): greedy_optimize_with_roqc" << std::endl;
    graph = graph->greedy_optimize_with_roqc(&ctx, greedy_xfers, circuit_name,
                                             "", /*print_message=*/true,
                                             cost_function, timeout, "", start);
  }
  if (greedy_k >= 2 && elapsed_seconds() < (double)timeout) {
    std::cout << "Running greedy(k=2): greedy_optimize_with_local_search"
              << std::endl;
    graph = graph->greedy_optimize_with_local_search(
        &ctx, greedy_xfers, circuit_name, "", /*print_message=*/true,
        cost_function, timeout, "", /*continue_storing_all_steps=*/false,
        start);
  }
  if (greedy_k >= 3 && elapsed_seconds() < (double)timeout) {
    std::cout << "Running greedy(k=3): greedy_optimize_with_deeper_local_search"
              << std::endl;
    graph = graph->greedy_optimize_with_deeper_local_search(
        &ctx, greedy_xfers, circuit_name, "", /*print_message=*/true,
        cost_function, timeout, "", /*continue_storing_all_steps=*/false,
        start);
  }

  // QALM phase.
  // fixed_k > 0  → one pass with that exploration depth until the timeout
  //                (an empty queue is re-seeded with the best circuit).
  // fixed_k == 0 → advancing mode: start at greedy_k+1; a pass ends when its
  //                queue becomes empty, then k is incremented.
  if (fixed_k > 0) {
    std::size_t k = (std::size_t)fixed_k;
    double elapsed = elapsed_seconds();
    if (elapsed < (double)timeout) {
      printf("[%s] [QALM_K_START] k=%zu at %.3f seconds.\n",
             circuit_name.c_str(), k, elapsed);
      fflush(stdout);
      graph = graph->optimize_qalm(
          xfers, cost_function(graph.get()) * 1.05, circuit_name, "",
          /*print_message=*/true, cost_function, timeout, "",
          /*continue_storing_all_steps=*/false, start, initial_pool_size,
          exploration_pool_size, k, repeat_tolerance, exploration_increase,
          only_do_local_transformations, two_way_rotation_merging,
          enqueue_intermediate, seed, false, optimizer_config);
    }
  } else {
    std::size_t k = exploration_steps;
    while (true) {
      double elapsed = elapsed_seconds();
      if (elapsed >= (double)timeout) {
        break;
      }
      if (graph->gate_count() == 0) {
        // Nothing left to optimize.
        break;
      }
      printf("[%s] [QALM_K_START] k=%zu at %.3f seconds.\n",
             circuit_name.c_str(), k, elapsed);
      fflush(stdout);

      auto new_graph = graph->optimize_qalm(
          xfers, cost_function(graph.get()) * 1.05, circuit_name, "",
          /*print_message=*/true, cost_function, timeout, "",
          /*continue_storing_all_steps=*/false, start, initial_pool_size,
          exploration_pool_size, k, repeat_tolerance, exploration_increase,
          only_do_local_transformations, two_way_rotation_merging,
          enqueue_intermediate, seed, /*end_pass_on_empty_queue=*/true,
          optimizer_config);
      graph = new_graph;
      if (runtime && runtime->stopped)
        break;
      // Experimental policies cap k; DefaultPolicy keeps uncapped advancement.
      k = runtime && !runtime->policy.legacy()
              ? std::min(runtime->k + 1, runtime->policy.max_k)
              : k + 1;
    }
  }

  if (runtime) {
    // Print the graph whose snapshot was committed before the deadline. A
    // lower-cost graph returned by late work must not replace the scored
    // output.
    graph = runtime->incumbent;
    runtime->event(
        "finish",
        "\"passes\":" + std::to_string(runtime->pass_count) +
            ",\"escalations\":" + std::to_string(runtime->escalations) +
            ",\"late_operations\":" + std::to_string(runtime->late_operations) +
            ",\"checkpoints\":" + std::to_string(runtime->checkpoints));
  }
  std::cout << "Optimized graph:" << std::endl;
  std::cout << graph->to_qasm();
  return 0;
}

int main(int argc, char **argv) {
  // Give the supervisor a nonzero status and a recognizable diagnostic when
  // policy validation or checkpoint persistence fails.
  try {
    return run(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "QALM_POLICY_FAILURE: " << error.what() << '\n';
    return 2;
  }
}
