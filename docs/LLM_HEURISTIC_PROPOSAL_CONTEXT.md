# Optimizer heuristic proposals: portable instructions, batch schema v2

Contract revision: `phase5_proposal_contract_v4`. Choose `qalm`, `bandit`,
`mcts`, `vns`, or `annealing`, and tune every applicable search parameter,
optimizer-specific setting within the bounds below. Every method, including
QALM, puts its specific settings in **`optimizer_params`**. There is no
separate `policy` field in schema 2 proposals.
The shared optimization budget stays fixed at **60 seconds**.

This document is self-contained. You do not need repository access, a model
API, circuit files or the local testbed. Read it and return a single JSON
batch in the format below. Your task is to propose supported heuristic
combinations before any batch evaluation. Do not claim to have run experiments.

## Objective and study boundaries

Find configurations that improve verified output relative to QALM's
immutable default within **60 optimization seconds per circuit/seed**. The
first ranking objective is mean paired normalized **total-gate** gain. CX
count and logical depth are reported separately; do not combine them into a
new objective or assume that fewer gates always means lower CX or depth.

Supported inputs are unitary OpenQASM 2 circuits with at most **20 declared
qubits**, including idle wires, in the `h`, `x`, `cx`, `rz`, `rx`, `ry` basis.
Circuits vary in family, gate count and depth; qubit count alone does not
predict runtime. No measurement, reset, custom gates or arbitrary QASM edits
are permitted. CX is the only supported two-qubit gate. Logical depth assigns
unit duration to every gate; disjoint gates can share a layer. Each gate's
layer is one plus the maximum previous layer on its operand wires. This is
not hardware latency or two-qubit depth.

Propose one generic configuration per entry. Do not dispatch by circuit name,
path, hash, family, qubit count or runtime circuit features beyond the
implemented policy fields. Use only training evidence explicitly supplied
with this document. No validation/test circuits, results or leaderboard
feedback are supplied here or authorized for proposal selection. Earlier
local exposure limits a future held-out claim; this batch establishes a
comparison on its declared training set, not unseen-family generalization.

## What QALM actually does

The engine is the paper artifact's QALM configuration (a), using trusted
Quartz equivalence-class rewrites and checked ROQC rotation optimization.
The supplementary `qalm_old` configuration (b), other search engines and
cross-machine published timings are not interchangeable baselines. The five
selectable optimizers share this trusted rewrite/ROQC engine, greedy passes,
deadline and checkpoint protocol. The steps below describe QALM exploration;
the optimizer reference explains the four alternative exploration algorithms.

1. Load the input and trusted rewrite set, configure the policy, and save an
   original-input fallback. These are setup. Start one shared steady clock.
2. Run greedy preprocessing passes k=1 through `greedy_k` (default 2), sharing
   the deadline. They combine trusted rewrites and checked ROQC, retaining
   objective improvements. Setting zero skips these passes.
3. Begin exploration at `fixed_k` when positive, otherwise `greedy_k + 1`
   (default 3). **k is a rewrite-walk length, not circuit depth.**
4. Pop up to `n_pool` queued candidates. For each, try rule/site pairs to
   create up to `n_branch` first-step branches. Walk each branch toward k
   total rewrites, counting the first rewrite. Inapplicable, over-bound and
   duplicate attempts are rejected. There are bounded attempts and deadline
   checks; a branch need not complete k successful rewrites.
5. With `local_only=1`, later walk sites are restricted to the neighborhood
   changed by the preceding rewrite. The first branch step uses global sites.
   Accepted temporary growth is bounded by 1.05 times the **pass-start**
   objective. A nondefault policy may tighten this cap, never enlarge it.
6. Run checked ROQC on branches on eligible rounds, then consider results
   for queueing and objective improvements. If ROQC fails or increases cost,
   retain the preceding circuit. Intermediate walk states may improve the
   incumbent even when `enqueue=0`. `enqueue=1` also admits eligible walk
   states to the queue, changing its size and visited bookkeeping.
7. In advancing mode, an empty queue ends the pass, resets pass queue/visited
   state/rewrite RNG, and starts another pass at the next k from the best
   returned circuit. In fixed mode, an empty queue reseeds the pass. The
   nondefault `restart_on_empty=1` also reseeds in advancing mode. Existing
   visited-set behavior is retained, including a clear after an unsuccessful
   reseeded round. There is no global promise never to revisit a circuit.
8. Only strict internal-cost improvements become new scored incumbents.
   Save each improved QASM before the deadline; the final score uses the
   last committed, numerically verified checkpoint. With `cost_mode=0`, equal
   gate counts do not replace the incumbent merely for lower CX or depth.
   With `cost_mode=1`, internal cost is total gates + 9 * CX; this can retain
   more total gates in exchange for fewer CX. The external ranking still uses
   total-gate gain against the original total-gate QALM baseline.

The same 60-second clock covers greedy passes, branching, walking, ROQC,
features, policy evaluation, telemetry and improved-checkpoint serialization,
counting, depth measurement and writes. No phase resets it. Initial setup,
separate numerical verification and shutdown are recorded separately. A late
ROQC result or checkpoint write cannot improve the scored result. An outer
watchdog allows 60 extra wall seconds for setup/shutdown; this does not extend
optimization. There is no LLM or Python call inside an optimization run.

More pool candidates, branches or larger k increase exploration **and** work
per round; they can reduce completed rounds and useful ROQC calls at 60 s.
More greedy work leaves less exploration time. Weighted sampling may favor
useful rewrites but reduce applicability and adds sampling overhead. Depth
priority requires depth computation. Intermediate enqueue may add diversity
and duplicate/queue overhead. ROQC deferral buys exploration time but may
delay the simplifications needed to find better circuits. There is no single
exploration percentage, acceptance probability or per-phase budget control.

## Parameter reference

`params` is required, but may be `{}`. Omitted keys inherit this immutable
vector. Omitted `optimizer_params` inherits the selected method's defaults;
for QALM that includes `kind: default`:

```json
{
  "greedy_k": 2,
  "n_pool": 1,
  "n_branch": 3,
  "repeat_tol": 1.5,
  "exp_increase": 0,
  "strictly_reducing": 0,
  "local_only": 1,
  "two_way": 0,
  "fixed_k": 0,
  "enqueue": 0,
  "cost_mode": 0
}
```

Bounds are inclusive. Integers must be JSON integer literals, not `true`,
`false` or decimal literals such as `2.0`. Numbers can be integer or decimal
literals and must be finite. Null does not mean inherit.

| Parameter | Type | Default | Allowed | Meaning / dependency |
|---|---|---:|---|---|
| `greedy_k` | integer | 2 | 0..3 | Highest greedy preprocessing pass; advancing exploration starts at this + 1. |
| `n_pool` | integer | 1 | 1..5 | Initial candidates expanded per round; cannot exceed policy `max_pool`. |
| `n_branch` | integer | 3 | 1..5 | Initial first-step branches per selected candidate; cannot exceed `max_branch`. |
| `fixed_k` | integer | 0 | 0..5 | 0 advances between passes; positive uses one reseeding pass. Stall policy can increase k even inside that fixed pass. |
| `repeat_tol` | number | 1.5 | 0.5..3 | Multiplies rule-count × current-site-count in the rule/site attempt ceiling for branch generation and each walk step. The implementation checks its counter with `>` before incrementing; this is not an acceptance probability. |
| `local_only` | integer | 1 | 0, 1 | Restrict later walk steps to the previous rewrite's neighborhood. 0 allows global sites. |
| `enqueue` | integer | 0 | 0, 1 | Enqueue eligible intermediate walk states; also changes visited insertion behavior. |
| `exp_increase` | integer | 0 | 0, 1 | QALM: increase k after 100 admitted first-step branches without a first-step improvement; later walk/ROQC gains do not reset that legacy counter. Nondefault policy `max_k` still caps it. Alternative optimizer behavior is described below. This is separate from advancing passes and stall scheduling. |
| `strictly_reducing` | integer | 0 | 0, 1 | 1 filters exploration rewrites toward minimum-internal-cost representatives of each equivalence class; tied representatives still have bidirectional rules, so the name does not guarantee every rewrite strictly reduces cost. Greedy preprocessing still uses the full rule set. |
| `two_way` | integer | 0 | 0, 1 | Select the checked two-way rotation-merging ROQC entry point for exploration exploitation. Greedy preprocessing retains its existing ROQC calls. |
| `cost_mode` | integer | 0 | 0, 1 | Internal incumbent cost: 0 = total gates; 1 = 1Q + 10 * CX = total + 9 * CX. Changes internal greedy/search/acceptance decisions, not external ranking or the immutable baseline. |

Static QALM proposals can change shared parameters while retaining
`optimizer_params.kind: default`.
"Default policy" means immutable decision rules, not necessarily the original
parameter vector. The actual baseline always uses both the original vector
and the immutable default policy; it is the timed schema-2 `phase3_default_v1`.
Earlier schema-1 final-only results cannot substitute for timed baseline jobs.

## Optimizer selection and hyperparameters

Set `optimizer` per proposal. Omission selects `qalm`. Set `optimizer_params`
to an object containing only fields belonging to that optimizer; omission or
`{}` inherits all of that optimizer's defaults. For `qalm`, this object holds
the nineteen QALM controls listed in the QALM reference below. Every optimizer
shares all eleven `params` fields above, with the applicability differences
below. Their raw and post-ROQC states are offered to the same timed incumbent
runtime; none can change rewrite semantics or the verifier.

| Optimizer | What its exploration does | Principal tradeoff |
|---|---|---|
| `qalm` | Expands a prioritized pool, branches and walks trusted rewrites, then exploits with ROQC. Can use default, random or stall declarative policies. | Cheap queue decisions versus wider/deeper exploration and ROQC work. |
| `bandit` | Discounted UCB chooses among rewrite-depth/locality arms. Each branch is a walk plus ROQC; reward is normalized global-best improvement per elapsed second. Cost-prioritized queue. | Adaptation and strategy coverage versus time spent trying unproductive arms. |
| `mcts` | UCT tree search with progressive widening, transpositions, one expansion per simulation, rollout and ROQC; backs up normalized improvement. | Reuse of tree evidence versus node/edge/feature overhead and memory. |
| `vns` | Shakes the incumbent at increasing rewrite depths, optionally tries a global neighborhood, then runs ROQC. Any improvement resets the neighborhood. | Systematic escape attempts versus repeated unsuccessful neighborhood trials. |
| `annealing` | Basin hopping: rewrite walk plus ROQC, accepting nonimproving current basins with Metropolis probability exp(-cost_delta / temperature). | Escaping local minima versus spending the short budget in worse basins. Global scored best is retained independently. |

QALM accepts `optimizer_params.kind` (`default`, `random` or `stall`) and
QALM-specific fields such as `stall_s` and queue/rewrite weights. Other
optimizers accept only their own hyperparameter names; they do not accept
QALM's `kind` or weights. All five use the same `optimizer_params` object
shape. The separate `policy` object is not allowed in new proposals.

All bounds are inclusive; integer fields require integer literals. All numeric
values must be finite. Zero has the special automatic/disabled meanings shown,
not an arbitrary zero-depth search.

### bandit

| Hyperparameter | Type | Default | Bounds | Meaning / dependency |
|---|---|---:|---|---|
| `ucb_exploration` | number | 2 | 0..100 | Coefficient inside the UCB square root; larger values encourage under-sampled strategies. |
| `discount` | number | 0.95 | 1e-06..1 | Decay applied to every arm reward and effective weight after a pull; smaller values forget older evidence faster. |
| `min_depth` | integer | 1 | 1..64 | First rewrite neighborhood/arm depth; cannot exceed the effective maximum. |
| `max_depth` | integer | 0 | 0..64 | 0 derives the depth cap from shared k (and explicit annealing proposal depth); a positive value overrides it. |
| `queue_limit` | integer | 2000 | 2..100000 | Maximum queued states before pruning. |
| `queue_keep` | integer | 0 | 0..99999 | 0 retains half the queue limit after pruning; positive values retain this many. Must be smaller than queue_limit. |

### mcts

| Hyperparameter | Type | Default | Bounds | Meaning / dependency |
|---|---|---:|---|---|
| `uct_exploration` | number | 2 | 0..100 | Coefficient inside the UCT square root; larger values encourage less-visited tree edges. |
| `widening_exponent` | number | 0.5 | 0.01..1 | Exponent in max(1, ceil(coefficient * (node_visits + 1)^exponent)). |
| `widening_coefficient` | number | 1 | 0.01..100 | Multiplier in progressive widening; larger values admit more outgoing tree edges. |
| `tree_limit` | integer | 2000 | 2..100000 | Maximum tree nodes; reaching it prevents adding new nodes, while existing edges can still be searched. |
| `restart_interval` | integer | 0 | 0..1000000 | Fixed-k MCTS: simulations per tree restart. 0 uses max(32, n_pool * n_branch). Inactive in advancing passes. |
| `max_depth` | integer | 0 | 0..64 | 0 derives the depth cap from shared k (and explicit annealing proposal depth); a positive value overrides it. |
| `queue_limit` | integer | 2000 | 2..100000 | Maximum queued states before pruning. |
| `queue_keep` | integer | 0 | 0..99999 | 0 retains half the queue limit after pruning; positive values retain this many. Must be smaller than queue_limit. |

### vns

| Hyperparameter | Type | Default | Bounds | Meaning / dependency |
|---|---|---:|---|---|
| `min_depth` | integer | 1 | 1..64 | First rewrite neighborhood/arm depth; cannot exceed the effective maximum. |
| `max_depth` | integer | 0 | 0..64 | 0 derives the depth cap from shared k (and explicit annealing proposal depth); a positive value overrides it. |
| `depth_step` | integer | 1 | 1..64 | Increase neighborhood depth after unsuccessful local/global trials, capped by effective max_depth. |
| `trials_per_neighborhood` | integer | 0 | 0..1000000 | Trials before changing neighborhood; 0 uses n_pool * n_branch. |
| `global_neighborhood` | integer | 1 | 0..1 | 1 enables the global fallback after local trials only when shared local_only is 0. |

### annealing

| Hyperparameter | Type | Default | Bounds | Meaning / dependency |
|---|---|---:|---|---|
| `initial_temperature` | number | 0 | 0..1000000000 | Positive values directly select the initial temperature; 0 derives max(minimum_temperature, abs(best_cost) * temperature_scale). |
| `temperature_scale` | number | 0.05 | 1e-09..100 | Multiplier used only when initial_temperature is 0. |
| `minimum_temperature` | number | 1 | 1e-09..1000000000 | Floor for the derived initial temperature; not a lower floor throughout cooling. Inactive when initial_temperature is positive. |
| `cooling_ratio` | number | 0.001 | 1e-09..1 | Final/initial temperature ratio in geometric cooling over remaining shared run time; 1 disables cooling. |
| `proposal_depth` | integer | 0 | 0..64 | 0 uses shared k; positive values set rewrite length. Effective automatic max_depth accommodates this value. |
| `max_depth` | integer | 0 | 0..64 | 0 derives the depth cap from shared k (and explicit annealing proposal depth); a positive value overrides it. |
| `proposals_per_pass` | integer | 0 | 0..1000000 | Advancing passes: number of Metropolis proposals, 0 uses n_pool * n_branch. Fixed-k mode continues to the deadline. |

### Interactions and automatic values

Initial shared k is `fixed_k` when positive, otherwise `greedy_k + 1`.
For the alternatives, automatic `max_depth=0` derives a cap from shared k;
annealing first takes max(k, explicit proposal_depth). With `exp_increase=1`,
that derived cap doubles. Explicit positive `max_depth` takes precedence and
must be at least `min_depth` or `proposal_depth` when applicable. With automatic
caps, bandit/VNS `min_depth` must fit the initial derived cap. For example,
initial k=3 permits min_depth=6 with exp_increase=1 and automatic max_depth;
min_depth=7 needs a sufficiently large explicit max_depth.

`exp_increase=1` has algorithm-specific effects: bandit can include the larger
arm-depth cap; VNS can sweep the larger derived neighborhood range; fixed-k
MCTS grows its horizon at restarts up to the cap; annealing samples proposal
length uniformly from 1 through its effective cap. It does not grant more
optimization time. For QALM the separate legacy counter rule appears in the
shared table; random/stall max_k caps it as well as driver advancement.

For bandit, `local_only=1` admits only local arms; 0 also admits global arms.
Its arms use unique depths from min_depth, clamped k/2, clamped k and the cap.
MCTS uses local/global sites according to local_only. VNS starts locally, with
global fallback only when local_only=0 and global_neighborhood=1. Annealing
uses local_only for its proposal walks. Empty local frontiers fall back to
available global sites in the shared alternative-search mechanics.

Pool and branch sizes directly bound QALM/bandit expansion. Their product is
also MCTS's advancing-pass simulation budget and the automatic VNS/annealing
trial/proposal budget. For fixed-k MCTS the product affects the automatic
restart interval. `enqueue=1` admits raw walk states to bandit/MCTS queues;
MCTS can use queued states as restart roots. VNS/annealing have no candidate
queue, so this flag has no additional effect there; raw improvements still
update the best. MCTS explicitly expands tree actions, while repeat_tol bounds
sampled rollout attempts; it does not limit every tree expansion attempt.

Advancing passes end on an empty QALM/bandit queue, a fully unsuccessful VNS
sweep, or a finite MCTS/annealing pass budget. Fixed-k searches continue until
the deadline, subject to QALM's explicit early-stop policy. QALM may raise a
nominal fixed k under stall/legacy escalation; the alternatives interpret it
as the pass's starting k and apply their own depth controls. Some knobs are
inactive under particular choices (for example annealing temperature_scale
with a positive initial_temperature). They remain recorded and validated;
inactive settings do not create extra implemented behavior.

## QALM optimizer_params reference

When `optimizer` is `qalm`, put these fields directly in `optimizer_params`.
All fields, including `kind`, are optional and inherit the defaults below.
Unknown fields are rejected. These fields
control QALM exploration; scheduling does not interrupt or reschedule greedy
preprocessing. No arbitrary expressions or user-supplied code are supported.

| Field | Type | Default | Allowed | Behavior |
|---|---|---:|---|---|
| `kind` | string | default | `default`, `random`, `stall` | `default` preserves original decisions; `random` enables configurable priority/sampling/restart/caps without stall escalation; `stall` also escalates on stalls. |
| `stall_s` | number | 2 | 0.001..300 | Stall escalation interval; used by `stall` only. Time since the later of the last committed improvement or escalation. |
| `stop_after_stall_s` | number | 0 | 0..3600 | 0 disables early stop; otherwise stop when an exploration-round schedule check sees this many seconds without a committed gain. Escalation does not reset this timer. |
| `max_k` | integer | 8 | 1..32 | Caps k for nondefault policies; must be at least `fixed_k` if positive, otherwise `greedy_k+1`. Default policy advancement remains uncapped. |
| `max_pool` | integer | 5 | 1..5 | At least initial `n_pool`; ceiling for stall escalation. |
| `max_branch` | integer | 5 | 1..5 | At least initial `n_branch`; ceiling for stall escalation. |
| `exploit_every` | integer | 1 | 1..8 | Run branch ROQC on rounds divisible by this value (rounds start at 1). Other rounds queue only eligible novel branches. Does not skip greedy ROQC. |
| `restart_on_empty` | integer | 0 | 0, 1 | 1 reseeds instead of ending an advancing pass. Fixed mode already reseeds. |
| `gate_weight` | number | 1 | -10..10 | Gates coefficient in cached queue score. |
| `cx_weight` | number | 0 | -10..10 | CX coefficient in cached queue score. |
| `depth_weight` | number | 0 | -10..10 | Logical-depth coefficient in cached queue score. |
| `age_weight` | number | 0 | -10..10 | Insertion-number coefficient; positive favors older entries when other features tie. |
| `gain_weight` | number | 0 | -10..10 | Subtracted coefficient on incumbent minus candidate objective at enqueue. Not the gain of the last rewrite. |
| `random_weight` | number | 0 | 0..10 | Coefficient on a separate seeded uniform queue draw in [0,1). |
| `reducing_weight` | number | 1 | 0.01..100 | Relative per-rule sampling weight when destination has fewer gates than source. |
| `neutral_weight` | number | 1 | 0.01..100 | Relative per-rule sampling weight when gate counts are equal. |
| `growing_weight` | number | 1 | 0.01..100 | Relative per-rule sampling weight when destination has more gates. |
| `cx_site_weight` | number | 1 | 0.01..100 | Weight per current CX site; other sites have weight 1. |
| `growth` | number | 0.05 | 0..0.05 | Tightens exploration ceiling to `(1 + growth) * pass_start_cost`, within the engine's 1.05 cap. |

All effective QALM optimizer-specific fields for `kind: default` must equal their table
defaults; even changing an unused cap is rejected. Set `optimizer_params.kind`
to `random` or `stall` to change numeric fields subject to caps/dependencies.
Omitting kind does not infer a mode from changed weights. A `random`
policy is **not automatically random**: the inherited `random_weight` is 0
and `gate_weight` is 1. Pure random queue priority requires explicitly setting
`gate_weight: 0` and `random_weight: 1` with the other score weights zero.

For a nondefault policy, the smaller cached queue score is preferred:

```text
gate_weight * gates + cx_weight * CX + depth_weight * depth
+ age_weight * insertion_number
- gain_weight * (incumbent_objective_at_enqueue - candidate_objective)
+ random_weight * seeded_uniform_0_to_1
```

Compute a score once on insertion, with FIFO insertion order breaking ties;
shrinking retains scores/order. Weights act on raw counts, not normalized
features. A small random coefficient may have little influence beside large
gate differences. Queue priority chooses the next search state; **the configured
internal cost still chooses the output**. Negative weights can favor expensive or
deeper search states, but cannot change output acceptance or the growth cap.

Rule weights are per trusted rule; class probability depends on both weight
and the number of rules in the class. Rule/site sampling proposes attempts,
not guaranteed valid rewrites. No weight may be zero. Uniform unit weights
preserve original rewrite draw order; nonuniform weights can change it.

On a stall, `stall` tries to increase pool, then branches, then k in capped
round-robin order, skipping fields already at cap. One available field grows
per escalation. Pool/branch increases persist across passes; the queue,
visited state and rewrite RNG reset with each advancing pass. Improvements
and escalation reset the escalation interval; checks happen at round
boundaries, so thresholds are not exact interrupt times. `random` still caps
advancing k and supports the other configurable controls; it does not perform
stall-triggered pool/branch/k escalation.

## Circuit family reference

All **26** family groups are described below. Training rows name one actual
frozen training input; other rows give a deliberately illustrative small
circuit/function example, not an identity or reconstruction of a sealed input.
These examples explain structure, not an allowed family-specific dispatch.
Legacy name clusters have incomplete functional specifications; uncertain
relationships are retained rather than invented. No optimization outcomes,
validation/test circuit identities or held-out statistics are supplied.

| Family group | Brief description | Example |
|---|---|---|
| `adders` | Reversible binary addition with carry propagation or carry lookahead; repeated controlled arithmetic patterns. | Illustrative: A two-bit ripple-carry adder mapping (a,b,0) to (a,a+b,carry). |
| `amplitude_estimation` | Coherent amplitude-estimation circuits alternate state preparation and controlled amplification; measurements are excluded. | Illustrative: two-iteration amplitude-estimation unitary for a one-qubit prepared amplitude. |
| `finite_field_multiplier` | Reversible multiplication over a binary finite field, decomposed into repeated controlled XOR/Toffoli patterns. | Training input `gf2^4_mult`. |
| `fourier_transform` | Quantum Fourier transforms combine basis changes and controlled phases across wires. | Illustrative: three-qubit QFT with Hadamards and controlled phase rotations, decomposed into CX/RZ. |
| `ground_state_estimation` | Ground-state-oriented estimation/preparation circuits combine state preparation and coherent evolution; individual upstream methods vary. | Illustrative: unitary that prepares a trial state and applies controlled two-spin evolution. |
| `grover_search` | Search/amplitude-amplification circuits alternate an oracle with diffusion reflections. | Illustrative: two-qubit Grover iteration marking the bit string 11. |
| `hidden_linear_function` | Hidden-linear-function problem circuits encode linear or quadratic Boolean structure in entangling/phase layers. | Illustrative: small graph-phase circuit followed by a Hadamard layer; no measurement included. |
| `hidden_weighted_bit` | Legacy hidden-weighted-bit Boolean-function circuits, reversibly embedded and decomposed into elementary gates. | Illustrative: four-input hidden-weighted-bit function, where input Hamming weight selects an output bit, with a reversible output wire. |
| `integer_multiplier` | Reversible binary integer multiplication uses partial products and carry arithmetic. | Illustrative: two-bit multiplier retaining its input registers and writing a four-bit product. |
| `modular_arithmetic` | Modular reduction/multiplication and related reversible modular-function networks; regular arithmetic subcircuits. | Training input `mod_mult_55`. |
| `multi_control_toffoli` | Multi-controlled bit flips decomposed into CX, single-qubit and phase gates; ancilla choices change cancellation structure. | Training input `barenco_tof_3`. |
| `phase_estimation` | Coherent phase estimation uses controlled powers of a unitary and an inverse Fourier transform. | Illustrative: two-control-qubit phase-estimation unitary for a single-qubit RZ target. |
| `qaoa` | Alternating cost-Hamiltonian and mixer layers, typically with repeated parameterized entanglers and one-qubit rotations. | Training input `qaoa_5`. |
| `quantum_gan` | Parameterized quantum generator circuits used in generative adversarial learning; ansatz details are input-specific. | Illustrative: two-wire generator with RY/RZ layers and a CX entangler; classical training is outside the circuit. |
| `reversible_alu` | Reversibly embedded arithmetic/logic-unit benchmark functions combining controlled arithmetic and logic. | Illustrative: reversible one-bit ALU that uses control wires to select XOR or addition while retaining inputs. |
| `reversible_comparators` | Legacy gt/comparator-style reversible functions; repeated controlled Boolean logic after decomposition. | Training input `4gt4-v0_78`. |
| `reversible_decoder` | Decoder/enable benchmark functions reversibly embedded into basis-state permutations. | Illustrative: two-to-four decoder writing four one-hot output wires while retaining its two inputs. |
| `reversible_hamming` | Related legacy ham* reversible benchmark variants. The local grouping records lineage, not a complete truth-table specification. | Illustrative: reversible parity-check network for a small Hamming-code syndrome; not a claimed reconstruction of a shipped ham* file. |
| `reversible_misc_conservative` | A conservative bucket for legacy reversible functions with uncertain relationships, including Gray-code-like examples; not one homogeneous algorithm. | Training input `graycode6_47`. |
| `reversible_rd` | Related legacy rd* reversible-function variants grouped conservatively; the local manifests do not specify their exact Boolean functions. | Illustrative: reversible Boolean permutation network; not a claimed reconstruction of a shipped rd* truth table. |
| `reversible_symmetry` | Related symmetry-function reversible benchmarks; local metadata does not provide every truth table. | Illustrative: reversible predicate that toggles an output when a three-bit input has Hamming weight two. |
| `reversible_urf` | Related legacy urf* reversible-function variants; exact functional specifications are absent from local grouping metadata. | Illustrative: multiwire reversible truth-table permutation synthesized as controlled bit flips; not a claimed shipped urf* specification. |
| `shor` | Coherent order-finding/factoring subroutines combine controlled modular arithmetic with Fourier-style processing. | Illustrative: order-finding unitary for a small odd modulus, before measurement and classical factor extraction. |
| `spin_simulation` | Trotter-like spin-evolution steps repeat local field rotations and interaction blocks; repetition creates merge/cancellation opportunities. | Training input `TFIM_step_10_4`. |
| `square_root` | Legacy reversible square-root arithmetic/function examples; exact encodings and ancilla conventions differ by input. | Illustrative: reversible integer square-root mapping retaining x and writing floor(sqrt(x)) to an output register. |
| `variational_eigensolver` | Parameterized variational trial-state ansatz circuits with rotation and entangling layers; classical energy minimization is external. | Illustrative: four-wire hardware-efficient ansatz with RY/RZ rotations and a CX chain. |

These are **input** statistics for the seven training examples above. Counts
preserve every declared wire, including idle wires; the 16 declared wires in
small reversible functions are intentional. Depth uses the logical definition
at the start of this document. Actual instances vary within each family.

| Family | Training example | Declared qubits | Total gates | CX | Depth |
|---|---|---:|---:|---:|---:|
| `finite_field_multiplier` | `gf2^4_mult` | 12 | 225 | 99 | 112 |
| `modular_arithmetic` | `mod_mult_55` | 9 | 119 | 48 | 55 |
| `multi_control_toffoli` | `barenco_tof_3` | 5 | 58 | 24 | 45 |
| `qaoa` | `qaoa_5` | 5 | 285 | 42 | 192 |
| `reversible_comparators` | `4gt4-v0_78` | 16 | 347 | 109 | 185 |
| `reversible_misc_conservative` | `graycode6_47` | 16 | 5 | 5 | 5 |
| `spin_simulation` | `TFIM_step_10_4` | 4 | 312 | 12 | 124 |

## Evaluation owned by the local testbed

The testbed selects one common training manifest before scores are seen, uses
exactly two paired seeds, **0 and 1**, for every method, and interleaves paired default/candidate runs.
It freezes the binary/runtime/ECC, evaluator/verifier, manifest, resources,
configuration hashes and order before execution. Every valid distinct
proposal gets 60 seconds on every registered circuit/seed, without eliminating
weak proposals by short screening. Existing 10-second runs are not batch data.
The full frozen training set contains **151 circuits, all with 4..20 declared
qubits**. Per distinct heuristic, 151 * 2 * 60 = 18,120 optimization seconds
(**5 hours 2 minutes**), plus setup and verification. The shared default costs
the same once per batch. A future seven-circuit 60-second pilot would take
14 optimization minutes per method; the current screen stage remains the
separate 10-second, seed-0 diagnostic.

Resources: same machine and one optimizer/numerical-library thread per job,
8 GiB Linux address-space limit per process, 60-second watchdog allowance,
120-second separate verification timeout. The testbed selects and freezes a
common concurrency of 1..4 workers (default 1); up to that many independent
circuit/seed blocks run concurrently. Methods within each block run in the
frozen shuffled order, with verification and retries inside the same slot.
At four workers, the ideal optimization time is about 1h 16m per method,
plus setup/verification and contention. Proposals cannot alter these settings, the
baseline, budget, seeds, circuits, verifier, resources or external ranking
objective. Internal `params.cost_mode` is selectable in 0..1 as documented.

Verification checks the exact scored checkpoint: all basis states through
8 qubits, with one shared global phase and tolerance 1e-8; otherwise four
seeded random-state probes through 20 qubits, seed `1701 + optimizer_seed`.
Random-state overlap error thresholds are 1e-9 strict and 1e-6 for a separately
labeled rounding pass. A strict basis failure cannot become a strict pass
through random probes. Numerical checks are evidence, not formal proof.
Skipped/unverifiable results cannot establish wins. Failure/equivalence
problems stay visible; failures receive -1 gain per metric and block winner
eligibility. A failed baseline also invalidates its comparison.

For each metric, paired gain is `(default - proposal) / max(default, 1)` on
the same circuit/seed/budget. Positive favors the proposal. Average seeds
inside each circuit, then weight circuits equally. Rank by mean total-gate
gain; exact ties remain ties. Retain CX/depth tradeoffs, failure counts,
per-case results and family-cluster bootstrap uncertainty. A batch without a
verified improvement is a valid result. Attribution and offline model costs
are retained separately from optimization runtime.

## Return format and reasoning request

Return **one JSON object only**, without Markdown fences or extra prose.
Unless the user gives a different count, propose **six distinct combinations**
covering exploitation, broader exploration, and parameter/policy interactions.
Include at least one proposal for each of the five optimizers and one
additional distinct QALM policy or tuned alternative. Each entry chooses its
own optimizer and hyperparameters; do not return one global optimizer for
the entire batch.
Include a conservative static proposal and alternatives with explicit,
falsifiable hypotheses. Avoid changing every field without a reason. Do not
return the unchanged baseline as one of the six. No performance claims or
invented experimental measurements. Explain expected directions or uncertainty
for total gates, CX and depth separately, and the main runtime/quality risks.

The batch has exactly `schema_version` (integer 2), `batch_id` and `proposals`
(a nonempty array). IDs must match `[A-Za-z0-9][A-Za-z0-9_.-]{0,95}` exactly.
Every entry requires `proposal_id`, `rationale`, `expected_effects`, `risks`,
and `params`. `expected_effects` has exactly `total_gates`, `cx_gates` and
`depth`, all nonblank strings. `rationale` and `risks` are nonblank strings.
Optional `optimizer` and `optimizer_params` select the method and its bounded
settings, using the same format for every method. QALM's `kind`, scheduling,
queue and rewrite fields live directly inside `optimizer_params`.
Do not return a top-level `policy` field, including `policy: {kind: default}`.
`budget_s` is not a proposal field and cannot be overridden.
Optional `source` is an object with
only `provider`, `model`, `response_id`, `generated_at` (nonblank strings) and
`offline_cost_usd` (finite nonnegative number). Omit unknown metadata; do not
guess model identity, generation time or cost. `generated_at` is reported
metadata, preferably an ISO timestamp, not a validated scheduling request.
Optional `raw_response` is a nonblank string containing the original response;
the collector may add it later. It is inert text, never a path to open or code
to execute. No other fields are allowed at any object level.

This five-entry illustration shows every optimizer, including a CX-weighted
internal cost and the optional boolean flags. Your response normally contains
six new combinations. These are hypotheses, not evaluated recommendations:

```json
{
  "schema_version": 2,
  "batch_id": "outside_model_uniform_round1",
  "proposals": [
    {
      "proposal_id": "example_stall_weighted",
      "rationale": "Start with cheap exploration and escalate pool, branches and k after stalls. Prefer reducing rules and modest CX/depth-aware queue priorities while retaining the total-gate output objective.",
      "expected_effects": {
        "total_gates": "May improve by spending more work only after inexpensive search stalls.",
        "cx_gates": "A small positive CX queue weight may favor useful lower-CX expansion points.",
        "depth": "A small positive depth queue weight may favor shallower expansion points."
      },
      "risks": "Scheduling can increase expensive ROQC work late in the budget; queue preferences do not guarantee better output metrics.",
      "params": {},
      "optimizer": "qalm",
      "optimizer_params": {
        "kind": "stall",
        "stall_s": 2,
        "max_k": 8,
        "max_pool": 5,
        "max_branch": 5,
        "cx_weight": 0.1,
        "depth_weight": 0.02,
        "age_weight": 0.001,
        "gain_weight": 0.1,
        "reducing_weight": 3,
        "cx_site_weight": 2
      }
    },
    {
      "proposal_id": "example_bandit",
      "rationale": "Allocate rewrite-depth strategies with discounted UCB; test whether recent improvement per second guides a short run.",
      "expected_effects": {
        "total_gates": "Uncertain; compare directly with the original QALM baseline.",
        "cx_gates": "May improve, especially under a CX-weighted internal cost; unmeasured.",
        "depth": "Uncertain; logical depth is measured separately."
      },
      "risks": "Illustrative only. Extra search bookkeeping, restricted rewrite paths or worse basins can reduce useful progress at 60 seconds.",
      "optimizer": "bandit",
      "optimizer_params": {
        "discount": 0.9,
        "ucb_exploration": 1.5,
        "max_depth": 6
      },
      "params": {
        "two_way": 1
      }
    },
    {
      "proposal_id": "example_mcts",
      "rationale": "Use bounded UCT and progressive widening with a narrower rule set; test whether tree reuse compensates for bookkeeping.",
      "expected_effects": {
        "total_gates": "Uncertain; compare directly with the original QALM baseline.",
        "cx_gates": "May improve, especially under a CX-weighted internal cost; unmeasured.",
        "depth": "Uncertain; logical depth is measured separately."
      },
      "risks": "Illustrative only. Extra search bookkeeping, restricted rewrite paths or worse basins can reduce useful progress at 60 seconds.",
      "optimizer": "mcts",
      "optimizer_params": {
        "uct_exploration": 1.5,
        "widening_exponent": 0.6,
        "tree_limit": 1000,
        "restart_interval": 32
      },
      "params": {
        "fixed_k": 3,
        "strictly_reducing": 1
      }
    },
    {
      "proposal_id": "example_vns",
      "rationale": "Try progressively deeper local and global neighborhoods, resetting after improvement.",
      "expected_effects": {
        "total_gates": "Uncertain; compare directly with the original QALM baseline.",
        "cx_gates": "May improve, especially under a CX-weighted internal cost; unmeasured.",
        "depth": "Uncertain; logical depth is measured separately."
      },
      "risks": "Illustrative only. Extra search bookkeeping, restricted rewrite paths or worse basins can reduce useful progress at 60 seconds.",
      "optimizer": "vns",
      "optimizer_params": {
        "min_depth": 2,
        "max_depth": 6,
        "depth_step": 2,
        "trials_per_neighborhood": 3,
        "global_neighborhood": 1
      },
      "params": {
        "greedy_k": 1,
        "local_only": 0,
        "exp_increase": 1
      }
    },
    {
      "proposal_id": "example_annealing",
      "rationale": "Explore post-ROQC basins using a CX-weighted internal objective while retaining the common total-gate ranking.",
      "expected_effects": {
        "total_gates": "Uncertain; compare directly with the original QALM baseline.",
        "cx_gates": "May improve, especially under a CX-weighted internal cost; unmeasured.",
        "depth": "Uncertain; logical depth is measured separately."
      },
      "risks": "Illustrative only. Extra search bookkeeping, restricted rewrite paths or worse basins can reduce useful progress at 60 seconds.",
      "optimizer": "annealing",
      "optimizer_params": {
        "initial_temperature": 0,
        "temperature_scale": 0.03,
        "minimum_temperature": 1,
        "cooling_ratio": 0.01,
        "proposal_depth": 3,
        "max_depth": 6,
        "proposals_per_pass": 10
      },
      "params": {
        "cost_mode": 1
      }
    }
  ]
}
```

## Acceptance, inheritance and equivalent submissions

The collector preserves the original batch and raw responses when available.
Malformed JSON, duplicate JSON object keys, nonfinite numbers or numeric
overflow, an unsupported schema version or an invalid outer envelope prevents
batch import. For a valid envelope, each malformed/unsupported entry is retained with explicit
reasons; valid peers remain available. Every occurrence of a repeated
`proposal_id` is rejected, even if its content is identical; use unique IDs
when merging outputs from several models.

Omitted optimizer/parameter values expand exactly to the defaults above.
For QALM, omitted `optimizer_params.kind` inherits `default`. The existing
validators enforce immutable default-mode QALM values and
initial-setting/cap dependencies. No fallback silently changes invalid
settings. Boolean numbers, decimal integer fields, nulls, unknown fields,
out-of-range values and changed evaluator-owned controls are rejected.

The collector hashes canonical JSON of the fully expanded `optimizer`,
`optimizer_params` and `params`, using SHA-256, sorted keys and
compact separators. Real-valued fields are normalized so 1 and 1.0 (or
signed zero) hash identically. Source metadata,
rationale, IDs, key order and explicit versus omitted defaults do not change
heuristic identity. Distinct validated effective configurations get distinct
identities; the contract does not try to prove behavioral equivalence of
different settings. Legacy schema-1 proposals with a separate policy object
are accepted for migration and normalized to this same uniform representation.
Always generate schema 2 proposals. Matching submissions share one future
evaluation and all keep attribution. A baseline-identical proposal maps to the baseline.

Before optimizer execution, the local importer must save complete **schema-2
timed experiments even for static proposals**, with hashes and a frozen
evaluation protocol. Collection-time expansion is not an execution plan.
Unsupported ideas include arbitrary schedules/expressions, new optimizer or
policy kinds, generated functions, online LLM calls, free acceptance probabilities, new
rewrite semantics, ROQC changes, model-controlled external ranking, executable
code/commands/paths and QASM edits. Put uncertainty in your rationale and
risks; do not encode unsupported controls.
