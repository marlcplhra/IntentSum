#!/usr/bin/env python3
"""
Stage 1 of SummAct: Generate sub-intentions (steps) from actions using a pre-trained LLM.

Strict reproduction of original create_steps.py:
  - Train split: task/intent is INCLUDED in the prompt (provides richer context)
  - Test split:  task/intent is EXCLUDED (prevents information leak)
  - Output format: "Sub-intentions: [step1, step2, ...]" parsed from LLM response
  - Results saved as {traj_id}_steps.json for use in Stage 2 training

Usage:
  # Generate steps for training data (includes intent in prompt)
  python create_steps.py --dataset aitz --split train

  # Generate steps for test data (excludes intent)
  python create_steps.py --dataset aitz --split test
"""

import json
import os
import sys
import argparse
import re
from pathlib import Path

import torch

from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# Reuse data loading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "text2intent"))
from OCRTextGUITrajectoryDataset import (
    load_json, resolve_action_name, find_target_element_id,
    filter_top_k_elements, ANDROID_CONTROL_ACTION_MAP,
)
from PIL import Image


def read_json_file(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)


def clean_text(text):
    return text.replace('\n', ' ').replace('\t', ' ').strip()


class StepsGenerator:
    """
    Generate sub-intentions (steps) from GUI actions using a pre-trained LLM.
    Matches original create_steps.py logic exactly.
    """

    def __init__(
        self,
        model_name_or_path: str,
        steps_prompt_file: str,
        max_history_steps: int = 5,
        top_k: int = 10,
        ocr_thresh: float = 0.8,
        compress_history: bool = False,
        dataset_mode: str = "aitz",
    ):
        print(f"[StepsGen] Loading model: {model_name_or_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=True, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
        self.tokenizer.padding_side = 'left'

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, local_files_only=True, trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.model.eval()

        # Read steps generation prompt
        with open(steps_prompt_file, 'r') as f:
            self.steps_prompt = f.read().strip()

        self.max_history_steps = max_history_steps
        self.top_k = top_k
        self.ocr_thresh = ocr_thresh
        self.compress_history = compress_history
        self.dataset_mode = dataset_mode

        if torch.cuda.is_available():
            self.model = self.model.to(torch.bfloat16)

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

    def _build_message(self, app_name, ocr_texts, actions_en, intent, include_task):
        """
        Build the message for steps generation.
        Matches original create_steps.py format exactly:

        Training (include_task=True):
            System: {prompt}
            User: Application: {app}
            Screen Context: {ocr}
            Task: {intent}
            Actions: {actions}

            # OUTPUT #

        Test (include_task=False):
            System: {prompt}
            User: Application: {app}
            Screen Context: {ocr}
            Actions: {actions}

            # OUTPUT #
        """
        ocr_str = ", ".join(ocr_texts[:15]) if ocr_texts else "(no OCR text detected)"
        actions_str = "\n".join(f"- {a}" for a in actions_en)

        if include_task:
            message = (
                f"Application: {app_name}\n"
                f"Screen Context: {ocr_str}\n"
                f"Task: {intent}\n"
                f"Actions: {actions_str}\n\n"
                f"# OUTPUT #\n"
            )
        else:
            message = (
                f"Application: {app_name}\n"
                f"Screen Context: {ocr_str}\n"
                f"Actions: {actions_str}\n\n"
                f"# OUTPUT #\n"
            )

        # Format as single string matching original: 'System: {prompt}User: {message}'
        full_text = f"System: {self.steps_prompt}\n\nUser: {message}"
        return full_text

    @torch.no_grad()
    def generate_steps(self, full_text: str) -> list:
        """Generate sub-intentions and parse the output."""
        model_inputs = self.tokenizer(
            [full_text], return_tensors="pt", truncation=True, max_length=4096
        ).to(self.device)

        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=512,
            do_sample=False,
            top_p=0.95,
            repetition_penalty=1.2,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        response = self.tokenizer.batch_decode(generated_ids)[0]

        # Parse: extract text after "# OUTPUT #"
        if "# OUTPUT #" in response:
            response = response.split("# OUTPUT #")[-1]

        # Parse: "Sub-intentions: [...]" (matching original create_steps.py line 74)
        if "Sub-intentions:" in response:
            answer = response.split("Sub-intentions:")[-1].split('\n')
        elif "sub-intentions:" in response:
            answer = response.split("sub-intentions:")[-1].split('\n')
        else:
            # Fallback: try to parse any list
            answer = response.split('\n')

        # Clean up (matching original create_steps.py lines 75-94 exactly)
        final_answer = []
        for a in answer:
            a = a.strip()
            if '</s>' in a:
                a = a.split('</s>')[0]
            if len(a) == 0:
                continue
            # Remove enclosing brackets
            if a[0] == '[':
                a = a[1:]
                if len(a) == 0:
                    continue
            while a[0] == '"':
                a = a[1:]
                if len(a) == 0:
                    break
            if len(a) == 0:
                continue
            while a[-1] in ['"', ',', ']']:
                a = a[:-1]
                if len(a) == 0:
                    break
            if len(a) == 0:
                continue
            final_answer.append(a)

        return final_answer

    def process_split(self, original_root, ocr_root, output_dir, split="train", sub_dirs=None):
        """Process all trajectories in a data split."""
        self.ocr_root = Path(ocr_root)
        original_root = Path(original_root)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        include_task = (split == "train")  # only train includes task in prompt

        if self.dataset_mode == "android_control":
            traj_dirs = sorted([d for d in original_root.iterdir() if d.is_dir()])
            sub_dirs_list = [""]  # placeholder
        else:
            if sub_dirs is None:
                sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
            sub_dirs_list = sub_dirs

        total_processed = 0
        for sub in sub_dirs_list:
            if self.dataset_mode == "android_control":
                dirs_to_process = traj_dirs
            else:
                sub_path = original_root / sub
                if not sub_path.exists():
                    continue
                dirs_to_process = sorted([d for d in sub_path.iterdir() if d.is_dir()])

            for traj_dir in tqdm(dirs_to_process, desc=f"Processing {sub or 'android_control'}"):
                steps_file = output_dir / f"{traj_dir.name}_steps.json"
                if steps_file.exists():
                    total_processed += 1
                    continue

                json_files = list(traj_dir.glob("*.json"))
                if not json_files:
                    continue

                try:
                    if self.dataset_mode == "android_control":
                        with open(json_files[0], 'r', encoding='utf-8') as f:
                            steps_data = json.load(f)
                    else:
                        steps_data = load_json(json_files[0])
                except Exception:
                    continue
                if not steps_data:
                    continue

                # Get instruction
                if self.dataset_mode == "android_control":
                    instruction = steps_data[0].get("cleaned_intent", "")
                    if instruction:
                        parts = instruction.split(";", 1)
                        instruction = parts[1].strip() if len(parts) > 1 else instruction.strip()
                else:
                    instruction = steps_data[0].get("instruction", "")
                if not instruction:
                    continue

                # Collect actions and OCR texts
                actions_en = []
                all_ocr_texts = []
                prev_touch_yx = None
                img_width, img_height = (1080, 2400) if self.dataset_mode == "android_control" else (1, 1)

                if self.compress_history and self.dataset_mode != "android_control":
                    import math
                    filtered = []
                    for s in steps_data:
                        t = s.get("result_touch_yx", [])
                        l = s.get("result_lift_yx", [])
                        try:
                            ai = int(s.get("result_action_type", 0))
                        except Exception:
                            ai = 0
                        if ai == 4 and t and l and len(t) >= 2 and len(l) >= 2:
                            if math.sqrt((float(l[0]) - float(t[0]))**2 + (float(l[1]) - float(t[1]))**2) >= 0.05:
                                continue
                        filtered.append(s)
                    steps_to_process = filtered[-self.max_history_steps:]
                elif self.dataset_mode == "android_control":
                    if self.compress_history:
                        filtered = [s for s in steps_data if s.get("action_type") != "scroll"]
                        steps_to_process = filtered[-self.max_history_steps:]
                    else:
                        steps_to_process = steps_data[-self.max_history_steps:]
                else:
                    steps_to_process = steps_data[-self.max_history_steps:]

                for step_idx, step in enumerate(steps_to_process):
                    if self.dataset_mode == "android_control":
                        step_id = step.get("step_id", step_idx)
                    else:
                        real_step_id = step.get("step_id",
                            len(steps_data) - len(steps_to_process) + step_idx)

                    if self.dataset_mode != "android_control":
                        img_path_str = step.get("image_path", "")
                        img_path = (traj_dir / Path(img_path_str).name) if img_path_str else \
                                   (traj_dir / f"{traj_dir.name}_{real_step_id}.png")
                        if img_path.exists():
                            try:
                                with Image.open(img_path) as img:
                                    img_width, img_height = img.size
                            except Exception:
                                pass

                    ui_positions, ui_text = self._get_ocr_data(
                        sub if not self.dataset_mode == "android_control" else "",
                        traj_dir.name,
                        step_id if self.dataset_mode == "android_control" else real_step_id,
                        img_width, img_height)

                    # Determine action
                    if self.dataset_mode == "android_control":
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
                    else:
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
                    if action_name in ("TAP", "TYPE", "long_press") and anchor_yx:
                        target_id = find_target_element_id(ui_positions, list(anchor_yx))

                    top_elements = filter_top_k_elements(
                        ui_positions, ui_text, anchor_yx,
                        top_k=self.top_k, img_height=img_height, img_width=img_width,
                        strategy="anchor", alpha=0.5)

                    # Track touch position for next TYPE step
                    if self.dataset_mode == "android_control":
                        if action_name in ("TAP", "TYPE", "long_press") and action_x is not None and action_y is not None:
                            prev_touch_yx = (float(action_y) / img_height, float(action_x) / img_width)
                    else:
                        if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0:
                            prev_touch_yx = (float(touch_yx[0]), float(touch_yx[1]))

                    for e in top_elements:
                        all_ocr_texts.append(e['text'])

                    # Natural language action description
                    if target_id != -1:
                        target_text = next((e['text'] for e in top_elements if e['id'] == target_id), "")
                        if target_text:
                            actions_en.append(f'Click the element with text "{target_text}"')
                        else:
                            actions_en.append(f'Click element [{target_id}]')
                    elif action_name in ("SCROLL",):
                        if self.dataset_mode != "android_control" and touch_yx and lift_yx:
                            dy = float(lift_yx[0]) - float(touch_yx[0]) if len(lift_yx) >= 1 and len(touch_yx) >= 1 else 0
                            direction = "down" if dy > 0 else "up" if dy < 0 else ""
                            actions_en.append(f'Scroll {direction}'.strip())
                        else:
                            direction = "down" if (anchor_yx and anchor_yx[0] > 0.5) else "up"
                            actions_en.append(f'Scroll {direction}')
                    elif action_name == "TYPE":
                        actions_en.append('Type text into the input field')
                    elif action_name == "open_app":
                        actions_en.append('Open the application')
                    elif action_name == "wait":
                        actions_en.append('Wait for the screen to load')
                    elif action_name == "long_press":
                        actions_en.append('Long press on the element')
                    elif action_name in ("PRESS_BACK", "navigate_back"):
                        actions_en.append('Navigate back')
                    elif action_name in ("PRESS_HOME", "navigate_home"):
                        actions_en.append('Navigate to the home screen')
                    elif action_name == "PRESS_ENTER":
                        actions_en.append('Press enter')
                    else:
                        actions_en.append(f'Perform {action_name}')

                # Deduplicate OCR texts
                seen = set()
                unique_ocr = []
                for t in all_ocr_texts:
                    ct = clean_text(t)
                    if ct and ct not in seen:
                        seen.add(ct)
                        unique_ocr.append(ct)

                # Build app name
                if self.dataset_mode == "android_control":
                    app_name = "Android Application"
                else:
                    sub_parts = sub.split('_') if sub else [traj_dir.name.split('_')[0]]
                    app_name = ' '.join(w.capitalize() for w in sub_parts)

                # Build message and generate steps
                full_text = self._build_message(app_name, unique_ocr, actions_en, instruction, include_task)
                steps = self.generate_steps(full_text)

                # Save
                with open(steps_file, 'w', encoding='utf-8') as f:
                    json.dump({"steps": steps, "traj_id": traj_dir.name}, f, ensure_ascii=False, indent=2)

                total_processed += 1

        print(f"[StepsGen] Processed {total_processed} trajectories in {split}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="aitz", choices=["aitz", "android_control"])
    parser.add_argument("--split", type=str, default="train", choices=["train", "test"])
    parser.add_argument("--model", type=str, default="/data/zhanyirui/LLM/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max_history_steps", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--ocr_thresh", type=float, default=0.8)
    parser.add_argument("--compress_history", action="store_true")
    args = parser.parse_args()

    if args.dataset == "android_control":
        original_root = f"/data/zhanyirui/gui/Android-Control/{args.split}"
        ocr_root = f"/data/zhanyirui/gui/Android-Control_ocr_results/{args.split}"
    else:
        original_root = f"/data/zhanyirui/gui/android_in_the_zoo/{args.split}"
        ocr_root = f"/data/zhanyirui/gui/android_in_the_zoo_ocr_results/{args.split}"

    output_dir = f"/data/zhanyirui/gui/screen2intent/baselines/SummAct/data/steps/{args.dataset}/{args.split}"
    prompt_file = os.path.join(os.path.dirname(__file__), "..", "prompts", "steps_generation_prompt.txt")

    import torch
    gen = StepsGenerator(
        model_name_or_path=args.model,
        steps_prompt_file=prompt_file,
        max_history_steps=args.max_history_steps,
        top_k=args.top_k,
        ocr_thresh=args.ocr_thresh,
        compress_history=args.compress_history,
        dataset_mode=args.dataset,
    )
    gen.process_split(original_root, ocr_root, output_dir, split=args.split)
