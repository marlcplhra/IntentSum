# Changelog

## Action-delta distribution — 2026-12-07

- Make action-guided OCR differencing, 3×2 layout, and native TYPE text the public default.
- Add prepared MemGUI-3K annotations alongside AndroidControl and AitZ.
- Include fixed AndroidControl data-scale splits and source-verified layout, module, and coordinate ablations.
- Provide root training/ablation entry points, dependency lists, data restoration, and English/Chinese documentation.
- Retain the canonical cached BiFact evaluator and exclude runtime artifacts and local credentials.

This is a packaging revision of existing research code. It does not announce new experimental scores or a paper acceptance.

## Earlier implementation

The previous GitHub implementation used temporal/spatial OCR filtering and two datasets. It remains available at [commit c9207a4](https://github.com/marlcplhra/IntentSum/tree/c9207a45ff00a7e985c093f7ddb05951cb663820). Its old baselines and directory layout are preserved there. The local release checkout also marks that commit with `legacy-before-action-delta` for publication alongside this revision.
