"""
SummAct dataset for GUI intent prediction — strict reproduction of original SummAct.

Original SummAct pipeline (Zhang et al., CHI 2025):
  Stage 1 (create_steps.py): LLM generates sub-intentions (steps) from actions
  Stage 2 (train.py): Fine-tune on actions + sub-intentions -> summary

Data format matches load_Mind2Web_dataset / load_MoTIF_dataset exactly:
  {"data": [query_input, summary_str]}
where query_input = task_description[0] + input_str + task_description[1]
"""

import json
import math
import os
from pathlib import Path

from PIL import Image

# Reuse OCRTextGUITrajectoryDataset utilities
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "text2intent"))
from OCRTextGUITrajectoryDataset import (
    load_json,
    resolve_action_name,
    find_target_element_id,
    filter_top_k_elements,
    ANDROID_CONTROL_ACTION_MAP,
)


def read_json_file(filename):
    with open(filename, 'r') as infile:
        return json.load(infile)


def format_one_action(action: str) -> str:
    """Matches original format_one_action exactly."""
    return f"- {action}\n"


def format_actions_list(actions: list) -> str:
    """Matches original format_actions_list exactly."""
    actions_str = ""
    for action in actions:
        actions_str += format_one_action(action)
    return actions_str


# ============================================================
# SummActPromptDataset — exact original interface
# ============================================================

class SummActPromptDataset:
    """
    Builds dataset in the exact format of original SummAct:

      dataset = [
          {"data": [query_input_str, summary_str]},
          ...
      ]

    where:
      query_input = task_description[0] + "\n" + input_str + task_description[1] + "\n"
      summary_str = "[SUMMARY] " + intent_text
    """

    def __init__(
        self,
        prompt_file: str,
        original_root: str,
        ocr_root: str,
        steps_json_dir: str = None,
        sub_dirs=None,
        max_history_steps: int = 3,
        top_k: int = 15,
        ocr_thresh: float = 0.8,
        compress_history: bool = False,
        dataset_mode: str = "aitz",
        ocr_filter_strategy: str = "anchor",
        alpha: float = 0.5,
        max_samples: int = None,
    ):
        # Read prompt file split by === (exact original pattern)
        with open(prompt_file, 'r') as f:
            self.task_description = f.read().split('===')
        if len(self.task_description) < 2:
            raise ValueError(
                f"Prompt file must contain '===' separator. Got {len(self.task_description)} parts."
            )

        self.original_root = Path(original_root)
        self.ocr_root = Path(ocr_root)
        self.steps_json_dir = Path(steps_json_dir) if steps_json_dir else None
        self.max_history_steps = max_history_steps
        self.top_k = top_k
        self.ocr_thresh = ocr_thresh
        self.compress_history = compress_history
        self.dataset_mode = dataset_mode
        self.ocr_filter_strategy = ocr_filter_strategy
        self.alpha = alpha

        if sub_dirs is None:
            self.sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
        else:
            self.sub_dirs = sub_dirs

        self.dataset = []
        self._build_dataset()

        if max_samples is not None:
            import random
            random.shuffle(self.dataset)
            self.dataset = self.dataset[:max_samples]

    # ---- OCR helpers (reused from OCRTextGUITrajectoryDataset) ----

    def _get_ocr_data(self, sub_dir, traj_id, step_idx, img_width, img_height):
        if self.dataset_mode == "android_control":
            file_name = f"{traj_id}_{step_idx}_res.json"
            ocr_json_path = self.ocr_root / traj_id / file_name
        else:
            file_name = f"{traj_id}_{step_idx}_res.json"
            ocr_json_path = self.ocr_root / sub_dir / traj_id / file_name

        if not ocr_json_path.exists():
            return [], []

        try:
            with open(ocr_json_path, 'r', encoding='utf-8') as f:
                ocr_data = json.load(f)
        except Exception:
            return [], []

        rec_texts = ocr_data.get("rec_texts", [])
        rec_scores = ocr_data.get("rec_scores", [])
        rec_polys = ocr_data.get("rec_polys", [])

        new_positions, new_texts = [], []
        for text, score, poly in zip(rec_texts, rec_scores, rec_polys):
            if score >= self.ocr_thresh and len(text.strip()) > 1:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                ymin = min(ys) / img_height if img_height > 0 else 0
                ymax = max(ys) / img_height if img_height > 0 else 0
                xmin = min(xs) / img_width if img_width > 0 else 0
                xmax = max(xs) / img_width if img_width > 0 else 0
                new_positions.append([ymin, xmin, ymax, xmax])
                new_texts.append(text)
        return new_positions, new_texts

    # ---- Build dataset in original SummAct format ----

    def _build_aitz(self):
        print(f"[SummAct] Building AitW dataset (OCR thresh={self.ocr_thresh})...")
        count = 0

        for sub in self.sub_dirs:
            sub_dir_path = self.original_root / sub
            if not sub_dir_path.exists():
                continue

            for traj_dir in sub_dir_path.iterdir():
                if not traj_dir.is_dir():
                    continue
                json_files = list(traj_dir.glob("*.json"))
                if not json_files:
                    continue

                try:
                    steps_data = load_json(json_files[0])
                except Exception:
                    continue
                if not steps_data:
                    continue

                instruction = steps_data[0].get("instruction", "")
                if not instruction:
                    continue

                # Collect OCR elements, actions, and steps
                actions_en = []
                all_ocr_texts = []
                prev_touch_yx = None

                if self.compress_history:
                    filtered = []
                    for s in steps_data:
                        t = s.get("result_touch_yx", [])
                        l = s.get("result_lift_yx", [])
                        try:
                            ai = int(s.get("result_action_type", 0))
                        except Exception:
                            ai = 0
                        if ai == 4 and t and l and len(t) >= 2 and len(l) >= 2:
                            ty, tx = float(t[0]), float(t[1])
                            ly, lx = float(l[0]), float(l[1])
                            if math.sqrt((ty - ly) ** 2 + (tx - lx) ** 2) >= 0.05:
                                continue
                        filtered.append(s)
                    steps_to_process = filtered[-self.max_history_steps:]
                else:
                    steps_to_process = steps_data[-self.max_history_steps:]

                for step_idx, step in enumerate(steps_to_process):
                    real_step_id = step.get("step_id",
                        len(steps_data) - len(steps_to_process) + step_idx)

                    img_path_str = step.get("image_path", "")
                    img_path = (traj_dir / Path(img_path_str).name) if img_path_str else \
                               (traj_dir / f"{traj_dir.name}_{real_step_id}.png")

                    img_width, img_height = 1, 1
                    if img_path.exists():
                        try:
                            with Image.open(img_path) as img:
                                img_width, img_height = img.size
                        except Exception:
                            pass

                    ui_positions, ui_text = self._get_ocr_data(
                        sub, traj_dir.name, real_step_id, img_width, img_height)

                    touch_yx = step.get("result_touch_yx", [])
                    lift_yx = step.get("result_lift_yx", [])
                    try:
                        action_int = int(step.get("result_action_type", 0))
                    except Exception:
                        action_int = 0
                    action_name = resolve_action_name(action_int, touch_yx, lift_yx)

                    if action_name == "TAP":
                        anchor_yx = (float(touch_yx[0]), float(touch_yx[1])) \
                            if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0 else None
                    elif action_name == "TYPE":
                        anchor_yx = prev_touch_yx
                    else:
                        anchor_yx = (0.2, 0.5)

                    target_id = -1
                    if action_name in ("TAP", "TYPE") and anchor_yx:
                        target_id = find_target_element_id(ui_positions, list(anchor_yx))

                    top_elements = filter_top_k_elements(
                        ui_positions, ui_text, anchor_yx,
                        top_k=self.top_k, img_height=img_height, img_width=img_width,
                        strategy=self.ocr_filter_strategy, alpha=self.alpha)

                    if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0:
                        prev_touch_yx = (float(touch_yx[0]), float(touch_yx[1]))

                    for e in top_elements:
                        all_ocr_texts.append(e['text'])

                    # Natural-language action description (like original convert_dataset.py)
                    if target_id != -1:
                        target_text = next((e['text'] for e in top_elements if e['id'] == target_id), "")
                        if target_text:
                            actions_en.append(f'Click the element with text "{target_text}"')
                        else:
                            actions_en.append(f'Click element [{target_id}]')
                    elif action_name == "SCROLL" and touch_yx and lift_yx:
                        dy = float(lift_yx[0]) - float(touch_yx[0]) if len(lift_yx) >= 1 and len(touch_yx) >= 1 else 0
                        direction = "down" if dy > 0 else "up" if dy < 0 else ""
                        actions_en.append(f'Scroll {direction}'.strip())
                    elif action_name == "TYPE":
                        actions_en.append('Type text into the input field')
                    elif action_name == "PRESS_BACK":
                        actions_en.append('Press the back button')
                    elif action_name == "PRESS_HOME":
                        actions_en.append('Press the home button')
                    elif action_name == "PRESS_ENTER":
                        actions_en.append('Press enter')
                    else:
                        actions_en.append(f'Perform {action_name}')

                # Load sub-intentions (steps) from pre-generated JSON
                steps = self._load_steps(traj_dir.name, instruction)

                # Deduplicate OCR texts
                seen = set()
                unique_ocr = []
                for t in all_ocr_texts:
                    ct = t.replace('\n', ' ').strip()
                    if ct and ct not in seen:
                        seen.add(ct)
                        unique_ocr.append(ct)

                # Build app name from trajectory directory
                sub_parts = sub.split('_')
                app_name = ' '.join(w.capitalize() for w in sub_parts)

                # Exact original prompt format:
                # task_description[0] + input_str + task_description[1]
                ocr_lines = ", ".join(unique_ocr[:15]) if unique_ocr else "(no OCR text detected)"
                input_str = (
                    f"## Application:\n{app_name}\n\n"
                    f"## Screen Context:\n{ocr_lines}\n\n"
                    f"## Actions (Each line is one action):\n"
                    f"{format_actions_list(actions_en)}"
                    f"## Sub-intentions summarised from these actions:\n"
                    f"{format_actions_list(steps)}"
                )
                query_input = f"{self.task_description[0]}\n{input_str}{self.task_description[1]}\n"

                # Target: [SUMMARY] + intent (exact original format)
                intent_clean = instruction.strip()
                summary_str = "[SUMMARY] " + intent_clean[0].upper() + intent_clean[1:]

                self.dataset.append({"data": [query_input, summary_str]})
                count += 1

        print(f"[SummAct] AitW dataset: {count} samples")

    def _build_android_control(self):
        print(f"[SummAct] Building Android-Control dataset (OCR thresh={self.ocr_thresh})...")
        count = 0

        for traj_dir in sorted(self.original_root.iterdir()):
            if not traj_dir.is_dir():
                continue
            json_files = list(traj_dir.glob("*.json"))
            if not json_files:
                continue

            try:
                with open(json_files[0], "r", encoding="utf-8") as f:
                    steps_data = json.load(f)
            except Exception:
                continue
            if not steps_data:
                continue

            instruction = steps_data[0].get("cleaned_intent", "")
            if not instruction:
                continue
            parts = instruction.split(";", 1)
            instruction = parts[1].strip() if len(parts) > 1 else instruction.strip()

            actions_en = []
            all_ocr_texts = []
            prev_touch_yx = None
            img_width, img_height = 1080, 2400

            if self.compress_history:
                filtered = [s for s in steps_data if s.get("action_type") != "scroll"]
                steps_to_process = filtered[-self.max_history_steps:]
            else:
                steps_to_process = steps_data[-self.max_history_steps:]

            for step_idx, step in enumerate(steps_to_process):
                step_id = step.get("step_id", step_idx)
                ui_positions, ui_text = self._get_ocr_data(
                    "", traj_dir.name, step_id, img_width, img_height)

                action_type_str = step.get("action_type", "")
                action_name = ANDROID_CONTROL_ACTION_MAP.get(action_type_str, action_type_str)
                action_x = step.get("action_x")
                action_y = step.get("action_y")

                if action_name in ("TAP", "TYPE", "long_press") and action_x is not None and action_y is not None:
                    anchor_yx = (float(action_y) / img_height, float(action_x) / img_width)
                elif action_name == "TYPE":
                    anchor_yx = prev_touch_yx
                else:
                    anchor_yx = (0.2, 0.5)

                target_id = -1
                if action_name in ("TAP", "TYPE", "long_press") and anchor_yx:
                    target_id = find_target_element_id(ui_positions, list(anchor_yx))

                top_elements = filter_top_k_elements(
                    ui_positions, ui_text, anchor_yx,
                    top_k=self.top_k, img_height=img_height, img_width=img_width,
                    strategy=self.ocr_filter_strategy, alpha=self.alpha)

                if action_name in ("TAP", "TYPE", "long_press") and action_x is not None and action_y is not None:
                    prev_touch_yx = (float(action_y) / img_height, float(action_x) / img_width)

                for e in top_elements:
                    all_ocr_texts.append(e['text'])

                # Natural-language action description
                if target_id != -1:
                    target_text = next((e['text'] for e in top_elements if e['id'] == target_id), "")
                    if target_text:
                        actions_en.append(f'Click the element with text "{target_text}"')
                    else:
                        actions_en.append(f'Click element [{target_id}]')
                elif action_name == "SCROLL":
                    direction = "down" if anchor_yx[0] > 0.5 else "up"
                    actions_en.append(f'Scroll {direction}')
                elif action_name == "TYPE":
                    actions_en.append('Type text into the input field')
                elif action_name == "open_app":
                    actions_en.append('Open the application')
                elif action_name == "wait":
                    actions_en.append('Wait for the screen to load')
                elif action_name == "long_press":
                    actions_en.append('Long press on the element')
                elif action_name == "navigate_back":
                    actions_en.append('Navigate back')
                elif action_name == "navigate_home":
                    actions_en.append('Navigate to the home screen')
                else:
                    actions_en.append(f'Perform {action_name}')

            # Final state
            final_step_id = len(steps_data)
            final_positions, final_text = self._get_ocr_data(
                "", traj_dir.name, final_step_id, img_width, img_height)
            if final_positions:
                final_elements = filter_top_k_elements(
                    final_positions, final_text, (0.5, 0.5),
                    top_k=self.top_k, img_height=img_height, img_width=img_width,
                    strategy=self.ocr_filter_strategy, alpha=self.alpha)
                for e in final_elements:
                    all_ocr_texts.append(e['text'])

            # Load sub-intentions
            steps = self._load_steps(traj_dir.name, instruction)

            # Deduplicate
            seen = set()
            unique_ocr = []
            for t in all_ocr_texts:
                ct = t.replace('\n', ' ').strip()
                if ct and ct not in seen:
                    seen.add(ct)
                    unique_ocr.append(ct)

            # Build app name
            app_name = "Android Application"

            # Exact original prompt format
            ocr_lines = ", ".join(unique_ocr[:15]) if unique_ocr else "(no OCR text detected)"
            input_str = (
                f"## Application:\n{app_name}\n\n"
                f"## Screen Context:\n{ocr_lines}\n\n"
                f"## Actions (Each line is one action):\n"
                f"{format_actions_list(actions_en)}"
                f"## Sub-intentions summarised from these actions:\n"
                f"{format_actions_list(steps)}"
            )
            query_input = f"{self.task_description[0]}\n{input_str}{self.task_description[1]}\n"

            intent_clean = instruction.strip()
            summary_str = "[SUMMARY] " + intent_clean[0].upper() + intent_clean[1:]

            self.dataset.append({"data": [query_input, summary_str]})
            count += 1

        print(f"[SummAct] Android-Control dataset: {count} samples")

    def _load_steps(self, traj_id: str, instruction: str = "") -> list:
        """Load pre-generated sub-intentions (steps) from JSON file."""
        if self.steps_json_dir is None:
            return ["Complete the described task"]

        steps_file = self.steps_json_dir / f"{traj_id}_steps.json"
        if not steps_file.exists():
            return ["Complete the described task"]

        try:
            with open(steps_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data.get("steps", data.get("sub_intentions", ["Complete the described task"]))
            elif isinstance(data, list):
                return data
        except Exception:
            pass
        return ["Complete the described task"]

    def _build_dataset(self):
        if self.dataset_mode == "android_control":
            self._build_android_control()
        else:
            self._build_aitz()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def summact_collate_fn(batch):
    """Collate: extract query_input and summary_str for tokenization."""
    queries = [item["data"][0] for item in batch]
    summaries = [item["data"][1] for item in batch]
    return {"queries": queries, "summaries": summaries}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="aitz", choices=["aitz", "android_control"])
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--print_n", type=int, default=3)
    parser.add_argument("--max_history_steps", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    if args.dataset == "android_control":
        BASE = "/data/zhanyirui/gui/Android-Control"
        OCR = "/data/zhanyirui/gui/Android-Control_ocr_results"
    else:
        BASE = "/data/zhanyirui/gui/android_in_the_zoo"
        OCR = "/data/zhanyirui/gui/android_in_the_zoo_ocr_results"

    PROMPT_FILE = os.path.join(os.path.dirname(__file__), "prompts", "intent_summarisation_prompt.txt")

    ds = SummActPromptDataset(
        prompt_file=PROMPT_FILE,
        original_root=f"{BASE}/{args.split}",
        ocr_root=f"{OCR}/{args.split}",
        max_history_steps=args.max_history_steps,
        top_k=args.top_k,
        dataset_mode=args.dataset,
        max_samples=5,
    )

    print(f"\nTotal: {len(ds)} samples\n")
    for i in range(min(args.print_n, len(ds))):
        item = ds[i]
        print(f"=== Sample {i} ===")
        print(f"QUERY:\n{item['data'][0][:500]}...")
        print(f"\nSUMMARY: {item['data'][1]}")
        print()
