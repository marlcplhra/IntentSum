# BiFact evaluation

- All BiFact evaluations must use `scripts/bifact_evaluator.py` (which delegates
  to `scripts/bifact_cache.py`) with an explicit benchmark or `BIFACT_BENCHMARK`.
  Never issue uncached BiFact judge calls or bypass the cache using frozen copies.
- The original two-stage prompts are retained: cache gold decomposition, then
  jointly decompose the prediction and judge against the original gold/prediction.
  Do not substitute a separate prediction-decomposition or facts-only protocol.
- The persistent cache is `intentsum/cache/bifact/<benchmark>/`. Share it across
  methods and runs. Exact gold/prediction/facts and protocol identify assessments;
  method names, run paths, sample IDs and scores must not affect cache identity.
- Keep successful judgments immutable. Record failed attempts, retry failures,
  and never choose a response by score or turn an API failure into a zero score.
- For frozen training/ablation pipelines, evaluate the saved predictions with the
  canonical evaluator after inference instead of editing hashed source snapshots.
- Preserve existing prediction and evaluation artifacts. New reevaluations go in
  a new output directory; update paper scores only from complete validated runs.
- The current paper-wide rerun is driven by `scripts/run_bifact_global.py` with
  results under `output/bifact_global_20261118/` at the workspace root.
