Route 1 CSBM distributional MIA experiments
=============================================

This package is independent of the legacy Chameleon runner. It separates:

  membership_unit : label | node
  sampler         : uniform | degree_biased | profile_biased | snowball
  query_protocol  : full_symmetric | induced_symmetric | role_asymmetric

Experiments
-----------

E1  paired +|lambda|/-|lambda|, classifier alignment, odd/even neighbor tests
E2  label/node membership crossed with samplers and query protocols
E3  Gaussian, equal-variance, mixture, QQ, Wasserstein and tail calibration
E4  exact direct + graph-training + query decomposition and IF remainder
E5  fixed-sparse and growing-degree profile concentration
E6  degree/global-homophily preserving heterogeneity intervention
E7  oracle, graph-only, cross-fitted proxy and joint profile attacks
E8  graph-replicate, hierarchical, split-only, node-IID and block bootstrap
E9  Cora/Chameleon, deterministic binary top-2 and multiclass robustness
E10 true profile overlap weighting and one-to-one distributional matching
E11 paired linear-CE, GCN, GraphSAGE and heterophily-aware FAGCN transfer

Quick start
-----------

  python -m pip install -r requirements-route1.txt

  python scripts\run_route1_experiments.py ^
    --config configs\route1\smoke.yaml ^
    --run-id route1-smoke

  python scripts\validate_route1_run.py ^
    --run-dir results\route1\route1-smoke

Run all pilot experiments:

  python scripts\run_route1_experiments.py ^
    --config configs\route1\pilot.yaml ^
    --run-id route1-pilot

Analyze and plot:

  python scripts\analyze_route1_results.py ^
    --run-dir results\route1\route1-pilot

  python scripts\plot_route1_results.py ^
    --run-dir results\route1\route1-pilot

Run a stage and resume it later:

  python scripts\run_route1_experiments.py ^
    --config configs\route1\pilot.yaml ^
    --experiments E4,E1,E3 ^
    --run-id route1-pilot

  python scripts\run_route1_experiments.py ^
    --config configs\route1\pilot.yaml ^
    --experiments E4,E1,E3,E2,E5,E6,E7,E8,E9 ^
    --run-id route1-pilot --resume

Real graph files are never downloaded. E9.data_root must contain Cora raw
(cora.content/cora.cites) and/or Geom-GCN Chameleon raw files. Real features
are row-L1-normalized. max_feature_dim controls a deterministic Gaussian
projection; set it to null to use all input dimensions.

Primary artifacts
-----------------

  conditions/<experiment>/<condition-id>/*.csv.gz   resumable condition data
  tables/node_records.csv.gz                        node-level observations
  tables/trial_metrics.csv.gz                       graph/model metrics
  tables/decomposition.csv.gz                       exact/IF components
  tables/diagnostics.csv.gz                         score-law diagnostics
  tables/seed_ledger.csv.gz                         all reproducibility seeds
  tables/bootstrap_ci.csv.gz                        grouped/block intervals
  analysis/grouped_shadow_attacks.csv               held-out graph attacks
  analysis/signed_lambda_parity.csv                 E1 parity indices
  analysis/heterogeneity_graph_slopes.csv           paired E6 slopes
  analysis/scientific_gates.csv                     go/no-go decisions

Interpretation rules
--------------------

* Loss-only, neighbor and composite observations are never conflated.
* Histogram TV is an estimator; classifier advantage is a held-out lower bound,
  not exact Bayes TV.
* Graph-replicate inference is primary for synthetic studies. A real-graph
  block CI is conditional on that graph and is not cross-dataset uncertainty.
* Degree/profile-biased fixed-size inclusion propensities are estimated by
  Monte-Carlo Gumbel top-k; the number of draws is recorded in every artifact.
  Snowball propensity remains explicitly unavailable (all NaN), so propensity
  calibration metrics are skipped for snowball rather than fabricated.
* In E4, ridge keeps the base sample-count normalization fixed across all three
  counterfactual worlds. This isolates row and graph interventions and makes
  the LOO/Sherman identity exact.
* E6 variants are usable for causal comparison only when degree sequence and
  homophilous-edge count are exact, mean Psi stays within tolerance, and swaps
  actually move variance in the requested direction.
* Scientific hypotheses are emitted as SUPPORTED/FALSIFIED/INCONCLUSIVE. Only
  numerical implementation identities are hard assertions.

Recommended go/no-go order
--------------------------

1. E4: reject the current first-order proof route if normalized remainder is
   large or does not shrink.
2. E1: remove the odd-in-lambda claim if learned graph spillover becomes even
   after classifier alignment is accounted for.
3. E3: replace the single-Gaussian theorem with an empirical/mixture law when
   variance, GMM or low-FPR calibration checks fail.
4. Only then use E2 and E5-E9 to lock the threat model, asymptotics,
   observability, uncertainty and external validity.

Tests
-----

  python -m pytest tests\route1 -q

Research runner
---------------

  python scripts\run_route1_research.py ^
    --config configs\route1\research_smoke.yaml ^
    --run-id route1-research-smoke

Use configs\route1\main.yaml for 20 independent graphs at central gates and
configs\route1\factorial.yaml for 30-replica confirmation. Producer stages can
use --replica-shard INDEX/COUNT and --resume. Run shards sequentially for one
run ID; consumer stages E8/E10 must run after their source stages.

E6 uses nested checkpoints from common rewire proposal streams and treats a
failed nuisance/dose match as INCONCLUSIVE. E10 requires distributional balance
(SMD, variance, weighted KS and normalized Wasserstein), not mean balance alone.
E11 requires requirements-route1-neural.txt and never silently substitutes a
ridge model or another device.

CUDA determinism
----------------

The research entry points set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing
Torch and keep strict deterministic algorithms enabled. Runtime policy,
Torch/CUDA/cuDNN versions and device details are written to E11 training
diagnostics. Resume automatically recomputes legacy E11 conditions that lack
neural_reproducibility_version=2. Restart notebooks that initialized CUDA before
importing this package; do not disable deterministic algorithms as a workaround.
