import os
import json
import math
import ast
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image # 新增：用于获取原图尺寸以归一化坐标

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

def filter_top_k_elements(ui_positions, ui_text, anchor_yx, top_k=10, img_height=1, img_width=1):
    """
    根据 anchor_yx 锚点坐标，选择欧氏距离最近的 top_k 个元素。
    anchor_yx: (y, x) 归一化坐标元组；若为 None 则按原顺序返回。
    img_height/img_width: 用于补偿归一化坐标的宽高比，使距离计算在像素空间进行。
    """
    valid_elements = []
    for i in range(len(ui_positions)):
        text = ui_text[i] if i < len(ui_text) else ""
        clean_text = text.replace('\n', ' ').strip()
        if not clean_text: continue

        valid_elements.append({
            "id": i,
            "text": clean_text,
            "center": get_center(ui_positions[i])
        })

    if not valid_elements: return []

    if anchor_yx is None:
        return [valid_elements[:top_k]]

    # 按到锚点的像素空间欧氏距离排序（补偿归一化的宽高比差异）
    for e in valid_elements:
        dy_px = (e["center"][0] - anchor_yx[0]) * img_height
        dx_px = (e["center"][1] - anchor_yx[1]) * img_width
        e["distance"] = math.sqrt(dy_px**2 + dx_px**2)

    valid_elements.sort(key=lambda x: x["distance"])
    top_elements = valid_elements[:top_k]

    # 从上到下、从左到右排序；y 差值在容忍范围内视为同一行，行内按 x 排序
    # 返回按行分组的列表，同一行元素保持在同一行输出
    ROW_Y_TOL = 0.01  # 约半倍元素高度（OCR 元素中位高度 ~0.02）
    top_elements.sort(key=lambda e: e["center"][0])
    rows, row_start = [], 0
    for i in range(1, len(top_elements)):
        if top_elements[i]["center"][0] - top_elements[row_start]["center"][0] > ROW_Y_TOL:
            row = top_elements[row_start:i]
            row.sort(key=lambda e: e["center"][1])
            rows.append(row)
            row_start = i
    row = top_elements[row_start:]
    row.sort(key=lambda e: e["center"][1])
    rows.append(row)

    return rows

class OCRTextGUITrajectoryDataset(Dataset):
    def __init__(self, original_root, ocr_root, sub_dirs=None, max_history_steps=3, top_k=15, ocr_thresh=0.9, compress_history=False):
        # 🌟 新增 ocr_root 和 ocr_thresh 参数
        self.original_root = Path(original_root)
        self.ocr_root = Path(ocr_root)
        self.ocr_thresh = ocr_thresh
        self.max_history_steps = max_history_steps
        self.top_k = top_k
        self.compress_history = compress_history
        
        if sub_dirs is None:
            self.sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
        else:
            self.sub_dirs = sub_dirs
            
        self.trajectories = []
        self._build_index()

    def _get_ocr_data(self, sub_dir, traj_id, step_idx, img_width, img_height):
        """
        纯粹根据相对路径去读取 OCR json。
        注意：PaddleOCR 默认保存的 json 后缀是 _res.json
        """
        # 🌟 核心修改：文件名加上 _res.json
        file_name = f"{traj_id}_{step_idx}_res.json"
        ocr_json_path = self.ocr_root / sub_dir / traj_id / file_name
        
        if not ocr_json_path.exists():
            return [], [] # 找不到 OCR 结果，直接返回空
            
        try:
            with open(ocr_json_path, 'r', encoding='utf-8') as f:
                ocr_data = json.load(f)
        except Exception:
            return [], []

        rec_texts = ocr_data.get("rec_texts", [])
        rec_scores = ocr_data.get("rec_scores", [])
        rec_polys = ocr_data.get("rec_polys", [])
        
        new_positions = []
        new_texts = []
        
        for text, score, poly in zip(rec_texts, rec_scores, rec_polys):
            if score >= self.ocr_thresh:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                
                ymin = min(ys) / img_height if img_height > 0 else 0
                ymax = max(ys) / img_height if img_height > 0 else 0
                xmin = min(xs) / img_width if img_width > 0 else 0
                xmax = max(xs) / img_width if img_width > 0 else 0
                
                new_positions.append([ymin, xmin, ymax, xmax])
                new_texts.append(text)
                
        return new_positions, new_texts

    def _build_index(self):
        print(f"🔍 正在构建纯文本数据集 (融合 OCR 结果, 置信度阈值: {self.ocr_thresh})...")
        valid_traj_count = 0
        
        for sub in self.sub_dirs:
            sub_dir_path = self.original_root / sub
            if not sub_dir_path.exists(): continue
                
            for traj_dir in sub_dir_path.iterdir():
                if not traj_dir.is_dir(): continue
                json_files = list(traj_dir.glob("*.json"))
                if not json_files: continue
                
                try:
                    steps_data = load_json(json_files[0])
                except Exception: continue
                if not steps_data: continue
                
                instruction = steps_data[0].get("instruction", "")
                if not instruction: continue
                    
                trajectory_prompt_parts = ["Task: Predict user intent from GUI history."]

                # 若开启 compress_history，先删除所有 SCROLL 步骤（未找到目标的无用操作）
                if self.compress_history:
                    filtered = []
                    for s in steps_data:
                        t = s.get("result_touch_yx", [])
                        l = s.get("result_lift_yx", [])
                        try: ai = int(s.get("result_action_type", 0))
                        except: ai = 0
                        if ai == 4 and t and l and len(t) >= 2 and len(l) >= 2:
                            ty, tx = float(t[0]), float(t[1])
                            ly, lx = float(l[0]), float(l[1])
                            dist = math.sqrt((ty - ly) ** 2 + (tx - lx) ** 2)
                            if dist >= TAP_SCROLL_TOL:
                                continue  # 跳过 SCROLL
                        filtered.append(s)
                    steps_to_process = filtered[-self.max_history_steps:]
                else:
                    steps_to_process = steps_data[-self.max_history_steps:]
                # 从 history window 之前的那一步取 touch 坐标，初始化 prev_touch_yx
                prev_touch_yx = None
                all_steps = filtered if self.compress_history else steps_data
                if len(all_steps) > len(steps_to_process):
                    pre_step = all_steps[-(len(steps_to_process) + 1)]
                    pre_touch = pre_step.get("result_touch_yx", [])
                    if pre_touch and len(pre_touch) >= 2 and float(pre_touch[0]) >= 0:
                        prev_touch_yx = (float(pre_touch[0]), float(pre_touch[1]))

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

                    try: action_int = int(step.get("result_action_type", 0))
                    except: action_int = 0
                    action_name = resolve_action_name(action_int, touch_yx, lift_yx)

                    # 根据动作类型确定锚点坐标，用于筛选 top-k 元素
                    if action_name == "TAP":
                        if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0:
                            anchor_yx = (float(touch_yx[0]), float(touch_yx[1]))
                        else:
                            anchor_yx = None
                    elif action_name == "TYPE":
                        anchor_yx = prev_touch_yx  # 使用上一步的操作坐标
                    else:
                        # anchor_yx = (0.5, 0.5)  # 屏幕中心
                        anchor_yx = (0.2, 0.5)  # 屏幕上中心

                    # 查找目标元素（仅对 TAP 和 TYPE 有意义）
                    if action_name in ("TAP", "TYPE") and anchor_yx:
                        target_id = find_target_element_id(ui_positions, list(anchor_yx))
                    else:
                        target_id = -1

                    top_elements = filter_top_k_elements(
                        ui_positions, ui_text, anchor_yx,
                        top_k=self.top_k, img_height=img_height, img_width=img_width
                    )

                    # 记录当前步的触摸坐标供下一步 TYPE 使用
                    if touch_yx and len(touch_yx) >= 2 and float(touch_yx[0]) >= 0:
                        prev_touch_yx = (float(touch_yx[0]), float(touch_yx[1]))

                    trajectory_prompt_parts.append("Context Elements:")
                    for row in top_elements:
                        line = " ".join(f"[{e['id']}] '{e['text']}'" for e in row)
                        trajectory_prompt_parts.append(line)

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
                
        print(f"✅ 数据集构建完成！共生成 {valid_traj_count} 条结合 OCR 的轨迹数据。")

    def __len__(self): return len(self.trajectories)
    def __getitem__(self, idx): return self.trajectories[idx]

def text_collate_fn(batch):
    return {
        "inputs": [item["input_prompt"] for item in batch],
        "targets": [item["target_intent"] for item in batch],
        "traj_paths": [item["traj_path"] for item in batch]
    }
    
    
if __name__ == "__main__":
    # 1. 设定你的路径 (请根据实际情况修改 OCR_ROOT)
    # 按照你的目标数据路径 android_in_the_zoo/test/general/... 推断
    ORIGINAL_ROOT = "/data/zhanyirui/gui/android_in_the_zoo/test" 
    OCR_ROOT = "/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test"
    
    # 目标轨迹的 ID
    # TARGET_TRAJ_ID = "GENERAL-6147757242260494432"
    # TARGET_TRAJ_ID = "WEB_SHOPPING-193698001785153836"
    TARGET_TRAJ_ID = "GENERAL-8325909703942951644"

    print("🚀 初始化 Dataset 测试...")
    try:
        # 2. 实例化数据集 (为了加速测试，sub_dirs 可以只传入包含目标的目录)
        dataset = OCRTextGUITrajectoryDataset(
            original_root=ORIGINAL_ROOT,
            ocr_root=OCR_ROOT,
            sub_dirs=['general'], 
            max_history_steps=3,
            top_k=15,
            ocr_thresh=0.8
        )
        
        # 3. 遍历数据集，寻找指定的数据
        found = False
        print(f"\n🔍 正在查找目标轨迹: {TARGET_TRAJ_ID} ...")
        
        for i in range(len(dataset)):
            item = dataset[i]
            
            # 检查当前 item 的路径是否包含目标 ID
            if TARGET_TRAJ_ID in item["traj_path"]:
                print(f"✅ 找到目标数据! (位于 Dataset 索引: {i})")
                print("=" * 60)
                print("🎯 [Target Intent / 指令]:")
                print(item["target_intent"])
                print("-" * 60)
                print("📝 [Input Prompt / 结合 OCR 的历史轨迹提示词]:")
                print(item["input_prompt"])
                print("-" * 60)
                print("📁 [Trajectory Path / 原始轨迹路径]:")
                print(item["traj_path"])
                print("=" * 60)
                
                found = True
                break # 找到后就可以跳出循环了
                
        if not found:
            print(f"❌ 遍历完成，未找到包含 '{TARGET_TRAJ_ID}' 的数据。")
            print("💡 建议检查:")
            print(f"   1. {ORIGINAL_ROOT}/general 目录下是否存在该文件夹。")
            print(f"   2. 该文件夹内是否有 json 轨迹文件和 png 原图。")
            print(f"   3. {OCR_ROOT}/general/{TARGET_TRAJ_ID} 目录下是否存在对应的 _res.json OCR 文件。")

        # # 4. (可选) 测试 DataLoader 和 text_collate_fn
        # if len(dataset) > 0:
        #     print("\n📦 测试 DataLoader (Batch Size = 2)...")
        #     dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=text_collate_fn)
        #     sample_batch = next(iter(dataloader))
        #     print(f"Batch inputs 数量: {len(sample_batch['inputs'])}")
        #     print(f"Batch targets 数量: {len(sample_batch['targets'])}")

    except Exception as e:
        print(f"⚠️ 运行过程中出现错误: {e}")