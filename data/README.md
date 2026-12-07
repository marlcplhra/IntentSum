# Dataset contents

Only trajectory annotation JSON and frozen split membership are included. There are no screenshots, OCR caches, generated model prompts, predictions, or scores in the archives.

## Dataset sources

| Dataset | Source |
| --- | --- |
| Android in the Zoo (AitZ) | [CoAT / AitZ project](https://github.com/IMNearth/CoAT) |
| AndroidControl | [Prepared dataset used by the earlier IntentSum repository](https://huggingface.co/datasets/leosltl/Android-Control) |
| MemGUI-3K | [Dataset](https://huggingface.co/datasets/lgy0404/MemGUI-3K), [upstream preparation and image restoration](https://github.com/kwai/MemGUI-Agent) |

MemGUI-3K is an existing third-party dataset newly supported by this project. The bundled annotations are the project's prepared subset, not a claim to authorship of the upstream dataset.

| Archive | Contents | JSON files |
| --- | --- | ---: |
| `annotations/android_control.tar.gz` | Existing train/validation/test episode annotations | 15,283 |
| `annotations/aitz.tar.gz` | Existing train/test category and trajectory annotations | 2,504 |
| `annotations/memgui3k.tar.gz` | Prepared successful episodes, labels, and split manifest | 4,353 |

Archive sizes, byte counts, and SHA-256 checksums are in `annotations/manifest.json`. The AndroidControl annotations include the original empty episodes; the frozen sampling/training inventory retains its original filtering rules.

## Restore

From the repository root:

```bash
python tools/prepare_release_data.py
# Or restore one benchmark:
python tools/prepare_release_data.py --datasets android_control
```

Restoration is idempotent and refuses to overwrite differing data. MemGUI-3K image paths are updated to the current checkout and its relative split links are regenerated. AndroidControl subset order and IDs remain identical to the original templates; changing the absolute data path necessarily changes the local manifest/collection hash, which can change generated run directory names.

## Screenshots

Restore screenshots from your copies of the upstream datasets in this layout:

```text
Android-Control/{train,validation,test}/episode_<id>/episode_<id>_<step>.png
android_in_the_zoo/{train,test}/<category>/<trajectory>/<trajectory>_<step>.png
MemGUI-Agent/data/MemGUI-3K/images/<screenshot filename>
```

The exact image filenames are recorded in the annotations. Screenshots are excluded from this GitHub release. The prepared MemGUI-3K annotations are sufficient for the `ocr` and `train` stages once images are provided; regenerating them from scratch also requires the upstream raw train/test JSONL files.

The datasets retain their original attribution and usage terms. No new dataset license is assigned by this packaging step.
