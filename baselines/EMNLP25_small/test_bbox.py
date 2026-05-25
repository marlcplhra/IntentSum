import os
import json
import ast
from pathlib import Path
from PIL import Image, ImageDraw

def parse_field(value):
    if isinstance(value, str):
        try: return json.loads(value)
        except json.JSONDecodeError:
            try: return ast.literal_eval(value)
            except (ValueError, SyntaxError): return value
    return value

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for single_step in data:
        for x in list(single_step.keys()):
            single_step[x] = parse_field(single_step[x])
    return data

# 假设你有一个动作映射表，如果没有可以直接根据实际逻辑改写
ACTION_MAP = {
    0: "TAP",
    1: "TYPE",
    2: "SCROLL/SWIPE",
    3: "LONG_PRESS"
}


def draw_element_bounding_box(image_path, step_data):
    try:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        
        # 1. 获取动作发生的中心点 (相对坐标转绝对坐标)
        touch_yx = step_data.get("result_touch_yx", [])
        if not touch_yx or len(touch_yx) < 2:
            return image
            
        t_y, t_x = float(touch_yx[0]), float(touch_yx[1])
        abs_y, abs_x = int(t_y * height), int(t_x * width)
        
        # 2. 尝试在 ui_positions 中找到包含该点击点的 UI 控件
        ui_positions = step_data.get("ui_positions", [])
        best_box = None
        
        for pos_str in ui_positions:
            # 假设你的 ui_positions 是类似 "[ymin, xmin, ymax, xmax]" 的比例坐标
            # 需要根据你实际的 JSON 格式解析
            if isinstance(pos_str, list) and len(pos_str) == 4:
                ymin, xmin, ymax, xmax = [float(v) for v in pos_str]
                # 检查点击点是否在这个控件区域内
                if ymin <= t_y <= ymax and xmin <= t_x <= xmax:
                    # 将匹配到的控件比例坐标转换为绝对像素坐标
                    best_box = [
                        int(xmin * width), 
                        int(ymin * height), 
                        int(xmax * width), 
                        int(ymax * height)
                    ]
                    break
        
        # 3. 绘制红色边界框
        line_width = max(3, int(min(width, height) * 0.008))
        
        if best_box:
            # 如果找到了 UI 控件，框住整个控件（这是最符合论文的做法）
            draw.rectangle(best_box, outline="red", width=line_width)
        else:
            # Fallback: 如果数据集里没找到匹配的控件，就在点击点周围画一个固定大小的备用框
            box_size = int(min(width, height) * 0.04)
            draw.rectangle(
                [abs_x - box_size, abs_y - box_size, abs_x + box_size, abs_y + box_size],
                outline="red", width=line_width
            )
            
        return image
        
    except Exception as e:
        print(f"图像处理出错 {image_path}: {e}")
        return None

# ==========================================
# 本地验证 Demo (请修改为你真实的轨迹路径)
# ==========================================
if __name__ == "__main__":
    # 填入一个你想测试的具体轨迹目录
    test_traj_dir = Path("/data/zhanyirui/gui/android_in_the_zoo/train/general/GENERAL-1153536248345420949") 
    output_debug_dir = Path("./debug_bboxes")
    output_debug_dir.mkdir(parents=True, exist_ok=True)
    
    if test_traj_dir.exists():
        json_files = list(test_traj_dir.glob("*.json"))
        if json_files:
            steps_data = load_json(json_files[0])
            print(f"找到 {len(steps_data)} 个步骤，开始画框验证...")
            
            for idx, step in enumerate(steps_data):
                img_path = test_traj_dir / f"{test_traj_dir.name}_{idx}.png"
                if img_path.exists():
                    img_with_box = draw_element_bounding_box(img_path, step)
                    out_path = output_debug_dir / f"step_{idx}_with_box.png"
                    img_with_box.save(out_path)
                    print(f"✅ 保存可视化结果: {out_path}")