from ablation_modes import ABLATION_MODES, context_module, cache_builder
import os
import json
import math
import ast
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image # 新增：用于获取原图尺寸以归一化坐标
import random

from androidworld_data import action_anchor, episode_dirs, read_episode, screenshot_path
from memgui3k_data import image_path as memgui_image_path, read_episode as read_memgui_episode
from gui_context import filter_pointer_overlay

def parse_field(value):
    """智能解析可能被字符串化的字段"""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return value
    return value

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for single_step in data:
        for x in single_step.keys():
            single_step[x] = parse_field(single_step[x])
    return data

ACTION_MAP = {
    3: "TYPE",
    4: "DUAL_POINT",  # 根据 touch/lift 坐标进一步判断 TAP 或 SCROLL
    5: "PRESS_BACK",
    6: "PRESS_HOME",
    7: "PRESS_ENTER",
    10: "TASK_COMPLETE"
}

# TAP/SCROLL 判定容忍值：touch 与 lift 的欧氏距离小于此值视为 TAP
TAP_SCROLL_TOL = 0.05

def resolve_action_name(action_int, touch_yx, lift_yx):
    """根据 action_type 和 touch/lift 坐标解析具体动作名称"""
    action_name = ACTION_MAP.get(action_int, f"UNKNOWN_{action_int}")
    if action_name == "DUAL_POINT" and touch_yx and lift_yx:
        ty, tx = float(touch_yx[0]), float(touch_yx[1])
        ly, lx = float(lift_yx[0]), float(lift_yx[1])
        dist = math.sqrt((ty - ly) ** 2 + (tx - lx) ** 2)
        return "TAP" if dist < TAP_SCROLL_TOL else "SCROLL"
    return action_name

def get_center(pos):
    """计算 bounding box 的中心点 (y, x)"""
    if len(pos) < 4: return 0, 0
    return (pos[0] + pos[2]) / 2, (pos[1] + pos[3]) / 2

def find_target_element_id(ui_positions, touch_yx):
    if not touch_yx or len(touch_yx) < 2: return -1
    touch_y, touch_x = float(touch_yx[0]), float(touch_yx[1])
    if touch_y < 0 or touch_x < 0 or touch_y > 1 or touch_x > 1: return -1
        
    matched_indices = []
    for i, pos in enumerate(ui_positions):
        if len(pos) < 4: continue
        y1, x1, y2, x2 = pos[0], pos[1], pos[2], pos[3]
        if y1 <= touch_y <= y2 and x1 <= touch_x <= x2:
            matched_indices.append((i, (y2 - y1) * (x2 - x1)))
            
    if not matched_indices: return -1
    matched_indices.sort(key=lambda x: x[1])
    return matched_indices[0][0]

def filter_top_k_elements(ui_positions, ui_text, anchor_yx, top_k=10, img_height=1, img_width=1, strategy="anchor", alpha=0.5,
                          ablation_no_order_no_action=False):
    """
    根据不同的策略筛选 top_k 个 OCR 元素。
    strategy:
      - "anchor": 围绕 anchor_yx 锚点坐标，选择欧氏距离最近的 top_k 个元素（默认行为）
      - "random": 在屏幕内随机筛选 top_k 个元素
      - "top_down": 从上到下筛选 top_k 个元素
      - "weighted": 加权混合，alpha*top_k 来自 top_down，(1-alpha)*top_k 来自 anchor
      - "none": 不筛选，保留所有有效元素（忽略 top_k）
    anchor_yx: (y, x) 归一化坐标元组；若为 None 则按原顺序返回。
    img_height/img_width: 用于补偿归一化坐标的宽高比，使距离计算在像素空间进行。
    alpha: 仅在 strategy="weighted" 时生效，控制 top_down 的比例 (0~1)
    """
    valid_elements = []
    for i in range(len(ui_positions)):
        text = ui_text[i] if i < len(ui_text) else ""
        clean_text = text.replace('\n', ' ').strip()
        if len(clean_text) <= 1: continue

        valid_elements.append({
            "id": i,
            "text": clean_text,
            "center": get_center(ui_positions[i])
        })

    if not valid_elements: return []

    if strategy == "none":
        top_elements = valid_elements
    elif strategy == "random":
        if top_k >= len(valid_elements):
            top_elements = valid_elements
        else:
            top_elements = random.sample(valid_elements, top_k)
    elif strategy == "top_down":
        valid_elements.sort(key=lambda e: e["center"][0])
        top_elements = valid_elements[:top_k]
    elif strategy == "anchor":
        if anchor_yx is None:
            top_elements = valid_elements[:top_k]
        else:
            for e in valid_elements:
                dy_px = (e["center"][0] - anchor_yx[0]) * img_height
                dx_px = (e["center"][1] - anchor_yx[1]) * img_width
                e["distance"] = math.sqrt(dy_px**2 + dx_px**2)
            valid_elements.sort(key=lambda x: x["distance"])
            top_elements = valid_elements[:top_k]
    elif strategy == "weighted":
        k_topdown = max(1, int(top_k * alpha))
        k_anchor = top_k - k_topdown

        # top_down 部分
        td_sorted = sorted(valid_elements, key=lambda e: e["center"][0])
        top_down_picks = td_sorted[:k_topdown]
        top_down_ids = {e["id"] for e in top_down_picks}

        # anchor 部分：从剩余元素中选最近的
        if anchor_yx is None:
            anchor_picks = [e for e in td_sorted if e["id"] not in top_down_ids][:k_anchor]
        else:
            remaining = [e for e in valid_elements if e["id"] not in top_down_ids]
            for e in remaining:
                dy_px = (e["center"][0] - anchor_yx[0]) * img_height
                dx_px = (e["center"][1] - anchor_yx[1]) * img_width
                e["distance"] = math.sqrt(dy_px**2 + dx_px**2)
            remaining.sort(key=lambda x: x["distance"])
            anchor_picks = remaining[:k_anchor]

        top_elements = top_down_picks + anchor_picks
    else:
        raise ValueError(f"Unknown ocr_filter_strategy: {strategy}")

    if ablation_no_order_no_action:
        return top_elements

    # 从上到下、从左到右排序；y 差值在容忍范围内视为同一行，行内按 x 排序
    ROW_Y_TOL = 0.01  # 约半倍元素高度（OCR 元素中位高度 ~0.02）
    top_elements.sort(key=lambda e: e["center"][0])
    result, row_start = [], 0
    for i in range(1, len(top_elements)):
        if top_elements[i]["center"][0] - top_elements[row_start]["center"][0] > ROW_Y_TOL:
            row = top_elements[row_start:i]
            row.sort(key=lambda e: e["center"][1])
            result.extend(row)
            row_start = i
    row = top_elements[row_start:]
    row.sort(key=lambda e: e["center"][1])
    result.extend(row)

    return result

# Action type string → canonical name for Android-Control
ANDROID_CONTROL_ACTION_MAP = {
    "click": "TAP",
    "input_text": "TYPE",
    "scroll": "SCROLL",
    "open_app": "open_app",
    "wait": "wait",
    "long_press": "long_press",
    "navigate_back": "navigate_back",
    "navigate_home": "navigate_home",
}


class OCRTextGUITrajectoryDataset(Dataset):
    def __init__(self, original_root, ocr_root, sub_dirs=None, max_history_steps=3, top_k=15, ocr_thresh=0.9,
                 compress_history=False, dataset_mode="aitz", debug_print_n=0, ocr_filter_strategy="anchor",
                 alpha=0.5, ablation_no_order_no_action=False, remove_debug_overlay=None,
                 context_mode="legacy", context_token_budget=1024, context_tokenizer=None):
        self.original_root = Path(original_root)
        self.ocr_root = Path(ocr_root)
        self.ocr_thresh = ocr_thresh
        self.max_history_steps = max_history_steps
        self.top_k = top_k
        self.compress_history = compress_history
        self.dataset_mode = dataset_mode
        self.debug_print_n = debug_print_n
        self.ocr_filter_strategy = ocr_filter_strategy
        self.alpha = alpha
        self.ablation_no_order_no_action = ablation_no_order_no_action
        self.remove_debug_overlay = (
            (context_mode in {'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'} or dataset_mode == 'memgui3k')
            if remove_debug_overlay is None else remove_debug_overlay
        )
        if context_mode == 'concat':
            self.remove_debug_overlay = False
        if context_mode not in {'legacy', 'evidence', 'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'}:
            raise ValueError(f'Unknown context mode: {context_mode}')
        if context_mode in {'evidence', 'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'}:
            if dataset_mode not in {'memgui3k', 'aitz', 'android_control'}:
                raise ValueError(
                    'Evidence context supports memgui3k, aitz, and android_control'
                )
            if context_tokenizer is None:
                raise ValueError('Evidence mode requires the actual model tokenizer')
            if compress_history or ablation_no_order_no_action:
                raise ValueError('Evidence mode cannot be combined with legacy history/action ablations')
        self.context_mode = context_mode
        self.context_token_budget = None if context_mode == 'action_delta_v2' else context_token_budget
        self.context_tokenizer = context_tokenizer

        if sub_dirs is None:
            self.sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
        else:
            self.sub_dirs = sub_dirs

        self.trajectories = []
        self._build_index()

    def _get_ocr_data(self, sub_dir, traj_id, step_idx, img_width, img_height, image_name=None):
        """读取 OCR json 文件，返回归一化后的 positions 和 texts。"""
        if self.dataset_mode in {"androidworld", "memgui3k"}:
            file_name = f"{Path(image_name).stem}_res.json"
            ocr_json_path = self.ocr_root / traj_id / file_name
        elif self.dataset_mode == "android_control":
            file_name = f"{traj_id}_{step_idx}_res.json"
            ocr_json_path = self.ocr_root / traj_id / file_name
        else:
            file_name = f"{traj_id}_{step_idx}_res.json"
            ocr_json_path = self.ocr_root / sub_dir / traj_id / file_name

        if not ocr_json_path.exists():
            if self.dataset_mode in {"androidworld", "memgui3k"}:
                dataset_name = "MemGUI-3K" if self.dataset_mode == "memgui3k" else "AndroidWorld"
                raise FileNotFoundError(
                    f"Missing {dataset_name} OCR: {ocr_json_path}. Run ocr_process.py "
                    f"--dataset {self.dataset_mode} on the prepared all directory first."
                )
            return [], []

        try:
            with open(ocr_json_path, 'r', encoding='utf-8') as f:
                ocr_data = json.load(f)
        except (OSError, ValueError):
            if self.dataset_mode in {"androidworld", "memgui3k"}:
                raise
            return [], []

        if self.dataset_mode in {"androidworld", "memgui3k"}:
            dataset_name = "MemGUI-3K" if self.dataset_mode == "memgui3k" else "AndroidWorld"
            required = ("rec_texts", "rec_scores", "rec_polys")
            if not isinstance(ocr_data, dict) or any(key not in ocr_data for key in required):
                raise ValueError(f"Invalid {dataset_name} OCR cache: {ocr_json_path}")
            if len({len(ocr_data[key]) for key in required}) != 1:
                raise ValueError(f"Mismatched {dataset_name} OCR arrays: {ocr_json_path}")

        rec_texts = ocr_data.get("rec_texts", [])
        rec_scores = ocr_data.get("rec_scores", [])
        rec_polys = ocr_data.get("rec_polys", [])

        new_positions = []
        new_texts = []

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

        if self.remove_debug_overlay:
            return filter_pointer_overlay(new_positions, new_texts)
        return new_positions, new_texts

    def _build_index_aitz(self):
        print(f"🔍 正在构建 AitW 纯文本数据集 (融合 OCR 结果, 置信度阈值: {self.ocr_thresh})...")
        valid_traj_count = 0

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

                trajectory_prompt_parts = ["Task: Predict user intent from GUI history."]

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
                            dist = math.sqrt((ty - ly) ** 2 + (tx - lx) ** 2)
                            if dist >= TAP_SCROLL_TOL:
                                continue
                        filtered.append(s)
                    steps_to_process = filtered[-self.max_history_steps:]
                else:
                    steps_to_process = steps_data[-self.max_history_steps:]
                prev_touch_yx = None

                for step_idx, step in enumerate(steps_to_process):
                    real_step_id = step.get("step_id", len(steps_data) - len(steps_to_process) + step_idx)

                    prompt_step_num = step_idx + 1
                    trajectory_prompt_parts.append(f"\n--- Step {prompt_step_num} ---")

                    img_path_str = step.get("image_path", "")
                    if img_path_str:
                        img_path = traj_dir / Path(img_path_str).name
                    else:
                        img_path = traj_dir / f"{traj_dir.name}_{real_step_id}.png"

                    img_width, img_height = 1, 1
                    if img_path.exists():
                        try:
                            with Image.open(img_path) as img:
                                img_width, img_height = img.size
                        except Exception:
                            pass

                    ui_positions, ui_text = self._get_ocr_data(
                        sub, traj_dir.name, real_step_id,
                        img_width, img_height,
                    )

                    touch_yx = step.get("result_touch_yx", [])
                    lift_yx = step.get("result_lift_yx", [])

                    try:
                        action_int = int(step.get("result_action_type", 0))
                    except Exception:
                        action_int = 0
                    action_name = resolve_action_name(action_int, touch_yx, lift_yx)

                    if action_name == "TAP":
                        if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0:
                            anchor_yx = (float(touch_yx[0]), float(touch_yx[1]))
                        else:
                            anchor_yx = None
                    elif action_name == "TYPE":
                        anchor_yx = prev_touch_yx
                    else:
                        anchor_yx = (0.2, 0.5)

                    if action_name in ("TAP", "TYPE") and anchor_yx:
                        target_id = find_target_element_id(ui_positions, list(anchor_yx))
                    else:
                        target_id = -1

                    top_elements = filter_top_k_elements(
                        ui_positions, ui_text, anchor_yx,
                        top_k=self.top_k, img_height=img_height, img_width=img_width,
                        strategy=self.ocr_filter_strategy, alpha=self.alpha,
                        ablation_no_order_no_action=self.ablation_no_order_no_action,
                    )

                    if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0:
                        prev_touch_yx = (float(touch_yx[0]), float(touch_yx[1]))

                    trajectory_prompt_parts.append("Context Elements:")
                    for e in top_elements:
                        trajectory_prompt_parts.append(f"[{e['id']}] '{e['text']}'")

                    if not self.ablation_no_order_no_action:
                        if target_id != -1:
                            action_desc = f"Action: {action_name} on [{target_id}]"
                        else:
                            if action_name == "SCROLL" and touch_yx and lift_yx:
                                action_desc = f"Action: {action_name} from (y:{touch_yx[0]:.2f}, x:{touch_yx[1]:.2f}) to (y:{lift_yx[0]:.2f}, x:{lift_yx[1]:.2f})"
                            else:
                                action_desc = f"Action: {action_name}"

                        trajectory_prompt_parts.append(action_desc)

                full_prompt = "\n".join(trajectory_prompt_parts)
                self.trajectories.append({
                    "input_prompt": full_prompt,
                    "target_intent": instruction,
                    "traj_path": str(traj_dir)
                })
                valid_traj_count += 1

        print(f"✅ AitW 数据集构建完成！共生成 {valid_traj_count} 条结合 OCR 的轨迹数据。")

    def _build_index_android_control(self):
        print(f"🔍 正在构建 Android-Control 纯文本数据集 (融合 OCR 结果, 置信度阈值: {self.ocr_thresh})...")
        valid_traj_count = 0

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

            # Android-Control uses "cleaned_intent" for the target
            instruction = steps_data[0].get("cleaned_intent", "")
            if not instruction:
                continue
            instruction = instruction.split(";", 1)[1].strip()

            trajectory_prompt_parts = ["Task: Predict user intent from GUI history."]

            if self.compress_history:
                filtered = [s for s in steps_data if s.get("action_type") != "scroll"]
                steps_to_process = filtered[-self.max_history_steps:]
            else:
                steps_to_process = steps_data[-self.max_history_steps:]
            prev_touch_yx = None

            for step_idx, step in enumerate(steps_to_process):
                prompt_step_num = step_idx + 1
                trajectory_prompt_parts.append(f"\n--- Step {prompt_step_num} ---")

                img_path_str = step.get("image_path", "")
                if img_path_str:
                    img_path = self.original_root / img_path_str
                else:
                    img_path = self.original_root / f"episode_{step.get('episode_id')}_{step.get('step_id')}.png"

                # Android-Control 截图尺寸固定为 1080×2400，无需读图
                img_width, img_height = 1080, 2400

                step_id = step.get("step_id", step_idx)
                ui_positions, ui_text = self._get_ocr_data(
                    "", traj_dir.name, step_id,
                    img_width, img_height,
                )

                action_type_str = step.get("action_type", "")
                action_name = ANDROID_CONTROL_ACTION_MAP.get(action_type_str, action_type_str)
                action_x = step.get("action_x")
                action_y = step.get("action_y")

                # Determine anchor_yx from pixel coordinates (normalize by image size)
                if action_name in ("TAP", "TYPE", "long_press") and action_x is not None and action_y is not None:
                    anchor_yx = (float(action_y) / img_height if img_height > 0 else 0,
                                 float(action_x) / img_width if img_width > 0 else 0)
                elif action_name == "TYPE":
                    anchor_yx = prev_touch_yx
                else:
                    anchor_yx = (0.2, 0.5)

                if action_name in ("TAP", "TYPE", "long_press") and anchor_yx:
                    target_id = find_target_element_id(ui_positions, list(anchor_yx))
                else:
                    target_id = -1

                top_elements = filter_top_k_elements(
                    ui_positions, ui_text, anchor_yx,
                    top_k=self.top_k, img_height=img_height, img_width=img_width,
                    strategy=self.ocr_filter_strategy, alpha=self.alpha,
                    ablation_no_order_no_action=self.ablation_no_order_no_action,
                )

                # Record current step's touch coordinates for next TYPE step
                if action_name in ("TAP", "TYPE", "long_press") and action_x is not None and action_y is not None:
                    prev_touch_yx = (float(action_y) / img_height if img_height > 0 else 0,
                                     float(action_x) / img_width if img_width > 0 else 0)

                trajectory_prompt_parts.append("Context Elements:")
                for e in top_elements:
                    trajectory_prompt_parts.append(f"[{e['id']}] '{e['text']}'")

                if not self.ablation_no_order_no_action:
                    if target_id != -1:
                        action_desc = f"Action: {action_name} on [{target_id}]"
                    else:
                        if action_name == "SCROLL" and action_x is not None and action_y is not None:
                            action_desc = f"Action: {action_name} at (y:{anchor_yx[0]:.2f}, x:{anchor_yx[1]:.2f})"
                        else:
                            action_desc = f"Action: {action_name}"

                    trajectory_prompt_parts.append(action_desc)

            # 添加最终结果截图（step_id = len(steps_data)，展示任务完成后的目标状态）
            final_step_id = len(steps_data)
            final_positions, final_text = self._get_ocr_data(
                "", traj_dir.name, final_step_id,
                img_width, img_height,
            )
            if final_positions:
                prompt_step_num = len(steps_to_process) + 1
                trajectory_prompt_parts.append(f"\n--- Step {prompt_step_num} ---")
                trajectory_prompt_parts.append("Context Elements:")
                final_elements = filter_top_k_elements(
                    final_positions, final_text, (0.5, 0.5),
                    top_k=self.top_k, img_height=img_height, img_width=img_width,
                    strategy=self.ocr_filter_strategy, alpha=self.alpha,
                    ablation_no_order_no_action=self.ablation_no_order_no_action,
                )
                for e in final_elements:
                    trajectory_prompt_parts.append(f"[{e['id']}] '{e['text']}'")
                if not self.ablation_no_order_no_action:
                    trajectory_prompt_parts.append("Action: TASK_COMPLETE")

            full_prompt = "\n".join(trajectory_prompt_parts)
            self.trajectories.append({
                "input_prompt": full_prompt,
                "target_intent": instruction,
                "traj_path": str(traj_dir)
            })
            if self.debug_print_n > 0 and valid_traj_count < self.debug_print_n:
                print(f"\n{'='*60}")
                print(f"🐛 [DEBUG] 样本 #{valid_traj_count}: {traj_dir.name}")
                print(f"{'='*60}")
                print(f"🎯 Target Intent:\n{instruction}")
                print(f"{'-'*60}")
                print(f"📝 Model Input:\n{full_prompt}")
                print(f"{'='*60}\n")

            valid_traj_count += 1

        print(f"✅ Android-Control 数据集构建完成！共生成 {valid_traj_count} 条结合 OCR 的轨迹数据。")

    def _build_index_androidworld(self):
        """Pair BEFORE OCR with actions; append only the last AFTER observation."""
        if self.max_history_steps <= 0:
            raise ValueError("max_history_steps must be positive")
        for traj_dir in episode_dirs(self.original_root):
            steps, label = read_episode(traj_dir)
            retained = [step for step in steps if not (
                self.compress_history and step["action"]["action_type"] == "scroll"
            )][-self.max_history_steps:]
            parts = ["Task: Predict user intent from GUI history."]
            # Resolve an unpositioned TYPE using the preceding touch even if truncated.
            anchors = {}
            previous_touch = None
            dimensions = {}
            for step in steps:
                with Image.open(screenshot_path(traj_dir, step["screenshot"])) as image:
                    width, height = image.size
                dimensions[id(step)] = (width, height)
                action_type = step["action"]["action_type"]
                anchor = action_anchor(step, width, height)
                if action_type == "input_text" and anchor is None:
                    anchor = previous_touch
                anchors[id(step)] = anchor
                if action_type in {"click", "long_press", "input_text"} and anchor is not None:
                    previous_touch = anchor

            def append_screen(name, number, width, height, anchor, action_name):
                positions, texts = self._get_ocr_data(
                    "", traj_dir.name, number, width, height, image_name=name,
                )
                elements = filter_top_k_elements(
                    positions, texts, anchor, top_k=self.top_k,
                    img_height=height, img_width=width,
                    strategy=self.ocr_filter_strategy, alpha=self.alpha,
                    ablation_no_order_no_action=self.ablation_no_order_no_action,
                )
                parts.extend([f"\n--- Step {number} ---", "Context Elements:"])
                parts.extend(f"[{element['id']}] '{element['text']}'" for element in elements)
                if not self.ablation_no_order_no_action:
                    target = find_target_element_id(positions, anchor) if action_name in {
                        "TAP", "TYPE", "long_press",
                    } else -1
                    # Never reference an OCR element that the spatial filter removed.
                    if target in {element["id"] for element in elements}:
                        parts.append(f"Action: {action_name} on [{target}]")
                    else:
                        parts.append(f"Action: {action_name}")

            for number, step in enumerate(retained, 1):
                width, height = dimensions[id(step)]
                action_type = step["action"]["action_type"]
                action_name = ANDROID_CONTROL_ACTION_MAP.get(action_type, action_type)
                anchor = anchors[id(step)]
                if action_type not in {"click", "long_press", "input_text"} or anchor is None:
                    anchor = (0.2, 0.5)
                append_screen(step["screenshot"], number, width, height, anchor, action_name)

            final_name = steps[-1]["after_screenshot"]
            with Image.open(screenshot_path(traj_dir, final_name)) as image:
                width, height = image.size
            append_screen(final_name, len(retained) + 1, width, height, (0.5, 0.5), "TASK_COMPLETE")
            full_prompt = "\n".join(parts)
            self.trajectories.append({
                "input_prompt": full_prompt, "target_intent": label["goal"].strip(),
                "traj_path": str(traj_dir), "task_template": label["task_template"],
            })
            if 0 < len(self.trajectories) <= self.debug_print_n:
                print(f"\n[AndroidWorld] {traj_dir.name}\nTarget: {label['goal']}\n{full_prompt}")
        print(f"AndroidWorld OCR dataset: {len(self.trajectories)} trajectories")

    def _build_index_memgui3k(self):
        """Use only released screenshot OCR and executed actions, with full goals as labels."""
        if self.max_history_steps <= 0:
            raise ValueError("max_history_steps must be positive")
        action_names = {
            **ANDROID_CONTROL_ACTION_MAP, "keyboard_enter": "PRESS_ENTER",
            "status": "TASK_COMPLETE",
        }
        for traj_dir in episode_dirs(self.original_root):
            steps, label, image_root = read_memgui_episode(traj_dir)
            retained = [step for step in steps if not (
                self.compress_history and step["action"]["action_type"] == "scroll"
            )][-self.max_history_steps:]
            parts = ["Task: Predict user intent from GUI history."]
            previous_touch = None
            anchors = {}
            dimensions = {}
            for step in steps:
                with Image.open(memgui_image_path(image_root, step["screenshot"])) as image:
                    width, height = image.size
                dimensions[id(step)] = (width, height)
                anchor = action_anchor(step, width, height)
                action_type = step["action"]["action_type"]
                if action_type == "input_text" and anchor is None:
                    anchor = previous_touch
                anchors[id(step)] = anchor
                if action_type in {"click", "long_press", "input_text"} and anchor is not None:
                    previous_touch = anchor
            for number, step in enumerate(retained, 1):
                width, height = dimensions[id(step)]
                action_type = step["action"]["action_type"]
                anchor = anchors[id(step)]
                if action_type not in {"click", "long_press", "input_text"} or anchor is None:
                    anchor = (0.5, 0.5) if action_type == "status" else (0.2, 0.5)
                positions, texts = self._get_ocr_data(
                    "", traj_dir.name, number, width, height, image_name=step["screenshot"],
                )
                elements = filter_top_k_elements(
                    positions, texts, anchor, top_k=self.top_k,
                    img_height=height, img_width=width,
                    strategy=self.ocr_filter_strategy, alpha=self.alpha,
                    ablation_no_order_no_action=self.ablation_no_order_no_action,
                )
                parts.extend([f"\n--- Step {number} ---", "Context Elements:"])
                parts.extend(f"[{element['id']}] '{element['text']}'" for element in elements)
                if not self.ablation_no_order_no_action:
                    action_name = action_names.get(action_type, action_type)
                    target = find_target_element_id(positions, anchor) if action_type in {
                        "click", "long_press", "input_text",
                    } else -1
                    if target in {element["id"] for element in elements}:
                        parts.append(f"Action: {action_name} on [{target}]")
                    else:
                        parts.append(f"Action: {action_name}")
            self.trajectories.append({
                "input_prompt": "\n".join(parts), "target_intent": label["goal"],
                "traj_path": str(traj_dir), "trajectory_id": label["trajectory_id"],
                "source_split": label["source_split"],
            })
            if 0 < len(self.trajectories) <= self.debug_print_n:
                print(f"\n[MemGUI-3K] {traj_dir.name}\nTarget: {label['goal']}\n{self.trajectories[-1]['input_prompt']}")
        print(f"MemGUI-3K OCR dataset: {len(self.trajectories)} trajectories")

    def _build_index_evidence(self):
        """Build full-history evidence prompts without reading goals in selection."""
        if self.context_mode in ABLATION_MODES:
            build_evidence_records = cache_builder(self.context_mode)
        elif self.context_mode == 'action_delta_v3_grid2_type':
            from action_delta_v3_grid2_type_cache import build_evidence_records
        elif self.context_mode == 'action_delta_v4_grid2_final':
            from action_delta_v4_grid2_final_cache import build_evidence_records
        elif self.context_mode == 'action_delta_v5':
            from action_delta_v5_cache import build_evidence_records
        elif self.context_mode == 'action_delta_v4':
            from action_delta_v4_cache import build_evidence_records
        elif self.context_mode == 'action_delta_v3':
            from action_delta_v3_cache import build_evidence_records
        elif self.context_mode == 'action_delta_v2':
            from action_delta_v2_cache import build_evidence_records
        elif self.context_mode == 'concat':
            from concat_context import build_evidence_records
        elif self.context_mode == 'action_delta':
            from action_delta_cache import build_evidence_records
        elif self.context_mode == 'evidence_v3':
            from evidence_cache_v3 import build_evidence_records
        elif self.context_mode == 'evidence_v2':
            from evidence_cache_v2 import build_evidence_records
        else:
            from evidence_cache import build_evidence_records
        from evidence_data import discover_evidence_episodes

        self.trajectories, self.evidence_preprocessing_stats = build_evidence_records(
            discover_evidence_episodes(self.original_root, self.dataset_mode),
            self.ocr_root.resolve(), self.context_tokenizer,
            self.context_token_budget, self.ocr_thresh, self.remove_debug_overlay,
            self.original_root.name, self.dataset_mode,
        )
        print(f'{self.dataset_mode} evidence dataset: {len(self.trajectories)} trajectories')

    def _build_index(self):
        if self.context_mode in {'evidence', 'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'}:
            self._build_index_evidence()
        elif self.dataset_mode == "android_control":
            self._build_index_android_control()
        elif self.dataset_mode == "androidworld":
            self._build_index_androidworld()
        elif self.dataset_mode == "memgui3k":
            self._build_index_memgui3k()
        elif self.dataset_mode == "aitz":
            self._build_index_aitz()
        else:
            raise ValueError(f"Unknown dataset_mode: {self.dataset_mode}")

    def __len__(self): return len(self.trajectories)
    def __getitem__(self, idx): return self.trajectories[idx]

def text_collate_fn(batch):
    result = {
        "inputs": [item["input_prompt"] for item in batch],
        "targets": [item["target_intent"] for item in batch],
        "traj_paths": [item["traj_path"] for item in batch]
    }
    if all("context_compression" in item for item in batch):
        result["context_compressions"] = [item["context_compression"] for item in batch]
    if all("gold_intent" in item for item in batch):
        result["gold_targets"] = [item["gold_intent"] for item in batch]
    if all("target_schema" in item for item in batch):
        result["target_schemas"] = [item["target_schema"] for item in batch]
    return result
    
    
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Debug/print OCRTextGUITrajectoryDataset samples")
    parser.add_argument("--dataset", type=str, default="android_control", choices=["aitz", "android_control", "androidworld", "memgui3k"])
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "val"])
    parser.add_argument("--print_n", type=int, default=5, help="Number of samples to print")
    parser.add_argument("--max_history_steps", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--ocr_thresh", type=float, default=0.8)
    parser.add_argument("--ocr_filter_strategy", type=str, default="anchor",
                        choices=["anchor", "random", "top_down", "weighted", "none"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--compress_history", action="store_true")
    parser.add_argument("--ablation_no_order_no_action", action="store_true",
                        help="Ablation: skip spatial reordering and action descriptions")
    parser.add_argument("--original_root", type=str, default=None)
    parser.add_argument("--ocr_root", type=str, default=None)
    args = parser.parse_args()

    if args.dataset == "android_control":
        BASE = "/data/zhanyirui/gui/Android-Control"
        OCR_BASE = "/data/zhanyirui/gui/Android-Control_ocr_results"
    elif args.dataset == "androidworld":
        BASE = str(Path(__file__).resolve().parents[1] / "datasets/androidworld/iid")
        OCR_BASE = str(Path(__file__).resolve().parents[1] / "datasets/androidworld/ocr")
    elif args.dataset == "memgui3k":
        BASE = str(Path(__file__).resolve().parents[1] / "datasets/memgui3k")
        OCR_BASE = str(Path(__file__).resolve().parents[1] / "datasets/memgui3k/ocr")
    else:
        BASE = "/data/zhanyirui/gui/android_in_the_zoo"
        OCR_BASE = "/data/zhanyirui/gui/android_in_the_zoo_ocr_results"

    original_root = args.original_root or f"{BASE}/{args.split}"
    ocr_root = args.ocr_root or (OCR_BASE if args.dataset in {"androidworld", "memgui3k"} else f"{OCR_BASE}/{args.split}")
    print(f"📦 Dataset: {args.dataset}, Split: {args.split}")
    print(f"📂 Original: {original_root}")
    print(f"📂 OCR:      {ocr_root}")

    dataset = OCRTextGUITrajectoryDataset(
        original_root=original_root,
        ocr_root=ocr_root,
        max_history_steps=args.max_history_steps,
        top_k=args.top_k,
        ocr_thresh=args.ocr_thresh,
        compress_history=args.compress_history,
        dataset_mode=args.dataset,
        debug_print_n=args.print_n,
        ocr_filter_strategy=args.ocr_filter_strategy,
        alpha=args.alpha,
        ablation_no_order_no_action=args.ablation_no_order_no_action,
    )
    print(f"✅ 总样本数: {len(dataset)}")
