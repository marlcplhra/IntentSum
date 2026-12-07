# Dataset contents

Only trajectory annotation JSON and frozen split membership are included. There are no screenshots, OCR caches, generated model prompts, predictions, or scores in the archives.

## Dataset sources

| Dataset | Source |
| --- | --- |
| Android in the Zoo (AitZ) | [CoAT / AitZ project](https://github.com/IMNearth/CoAT) |
| AndroidControl | [AndroidControl dataset](https://huggingface.co/datasets/leosltl/Android-Control) |
| MemGUI-3K | [Dataset](https://huggingface.co/datasets/lgy0404/MemGUI-3K), [upstream preparation and image restoration](https://github.com/kwai/MemGUI-Agent) |

The MemGUI-3K annotations contain successful trajectories, intent labels, and fixed train/validation/test splits prepared for IntentSum.

| Archive | Contents | JSON files |
| --- | --- | ---: |
| `annotations/android_control.tar.gz` | Train/validation/test episode annotations | 15,283 |
| `annotations/aitz.tar.gz` | Train/test category and trajectory annotations | 2,504 |
| `annotations/memgui3k.tar.gz` | Prepared successful episodes, labels, and split manifest | 4,353 |

Archive sizes, byte counts, and SHA-256 checksums are in `annotations/manifest.json`. The AndroidControl archive includes empty episodes; the sampling and training inventory excludes them.

## Restore

From the repository root:

```bash
python tools/prepare_release_data.py
# Or restore one benchmark:
python tools/prepare_release_data.py --datasets android_control
```

Restoration is idempotent and refuses to overwrite differing data. MemGUI-3K image paths are updated to the current checkout and its relative split links are regenerated. AndroidControl subset order and IDs match the bundled split templates; changing the absolute data path necessarily changes the local manifest/collection hash, which can change generated run directory names.

## Screenshots

Restore screenshots from your copies of the upstream datasets in this layout:

```text
Android-Control/{train,validation,test}/episode_<id>/episode_<id>_<step>.png
android_in_the_zoo/{train,test}/<category>/<trajectory>/<trajectory>_<step>.png
MemGUI-Agent/data/MemGUI-3K/images/<screenshot filename>
```

The exact image filenames are recorded in the annotations. Download screenshots separately from the dataset sources above. The prepared MemGUI-3K annotations are sufficient for the `ocr` and `train` stages once images are provided; regenerating them from scratch also requires the upstream raw train/test JSONL files.

Refer to the dataset providers for attribution and usage terms.
