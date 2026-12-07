# Distribution notes

This compact release was assembled on 2026-12-07 from the existing `IntentSum_GitHub` export after checking it against the current `intentsum/new_10_30` and shared `intentsum/scripts` sources. The original workspace and full export were not modified.

Included: the main runtime dependency closure, selected regression tests, three benchmark annotation archives, frozen AndroidControl splits, the data-scale entry point, and complete source-verified layout/module/coordinate ablation runtimes. Exploratory experiments, remote queues, decoder/vision experiments, and generated results are outside this compact release.

The maintained shared scripts inherit the existing export's removal of forced localhost proxy assignments. Model/context algorithms are unchanged. New packaging changes add common launch defaults, an ablation wrapper that routes evaluation to the maintained evaluator, portable tokenizer paths in two main test modules, and an exported local API configuration template.

`source_manifest.json` records source and distribution hashes of copied files. Frozen ablation sources are unchanged; the main tests' model-path changes do not affect training. An English README, Chinese guide, code map, changelog, dataset sources, and GitHub migration guide replace internal experiment diaries as the public documentation.

Validation for this revision is in `validation.json`. It covers syntax, the main regression tests, annotation restoration, source integrity, and command generation. It does not include a fresh environment install, full GPU training, real OCR extraction, or live BiFact calls. No experimental scores or project license are introduced by this packaging step. Dataset attribution and terms remain with their original providers.
