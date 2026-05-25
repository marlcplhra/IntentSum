import os
import json
import ast
import math
from pathlib import Path
from PIL import Image, ImageDraw

# ==========================================
# 1. JSON 解析辅助函数 (复用你的逻辑)
# ==========================================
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

ACTION_MAP = {
    1: "TAP", 2: "SCROLL/SWIPE", 3: "TAP", 4: "TYPE",
    5: "PRESS_BACK", 6: "PRESS_HOME", 7: "PRESS_ENTER", 10: "TASK_COMPLETE"
}

# ==========================================
# 2. 可视化绘制函数
# ==========================================
def draw_action_and_save(input_img_path, output_img_path, step_data):
    """
    自适应分辨率版本：标记的大小会根据图片尺寸自动缩放
    """
    try:
        image = Image.open(input_img_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        
        action_int = int(step_data.get("result_action_type", 0))
        action_name = ACTION_MAP.get(action_int, f"UNKNOWN_{action_int}")
        touch_yx = step_data.get("result_touch_yx", [])
        lift_yx = step_data.get("result_lift_yx", [])
        
        color = "blue"
        
        # 🌟 【动态比例计算区】
        # 以屏幕宽度的比例来决定线条粗细和标记大小，保证视觉一致性
        base_scale = min(width, height) 
        line_width = max(3, int(base_scale * 0.008)) # 宽度约占屏幕最短边的 0.8%
        
        # --- 绘制点击/输入动作 (+) ---
        if action_name in ["TAP", "TYPE"] and len(touch_yx) >= 2:
            if float(touch_yx[0]) >= 0 and float(touch_yx[1]) >= 0: # 过滤掉无效坐标
                y, x = float(touch_yx[0]), float(touch_yx[1])
                abs_x, abs_y = int(x * width), int(y * height)
                
                size = int(base_scale * 0.025) # 加号臂长约占屏幕 2.5%
                
                draw.line([(abs_x - size, abs_y), (abs_x + size, abs_y)], fill=color, width=line_width)
                draw.line([(abs_x, abs_y - size), (abs_x, abs_y + size)], fill=color, width=line_width)
            
        # --- 绘制滑动动作 (箭头) ---
        elif action_name == "SCROLL/SWIPE" and len(touch_yx) >= 2 and len(lift_yx) >= 2:
            if float(touch_yx[0]) >= 0 and float(touch_yx[1]) >= 0:
                start_y, start_x = float(touch_yx[0]), float(touch_yx[1])
                end_y, end_x = float(lift_yx[0]), float(lift_yx[1])
                
                sx, sy = int(start_x * width), int(start_y * height)
                ex, ey = int(end_x * width), int(end_y * height)
                
                draw.line([(sx, sy), (ex, ey)], fill=color, width=line_width)
                
                angle = math.atan2(ey - sy, ex - sx)
                arrow_angle = math.pi / 6 
                
                arrow_size = int(base_scale * 0.04) # 箭头头部约占屏幕 4%
                
                lw_x = ex - arrow_size * math.cos(angle - arrow_angle)
                lw_y = ey - arrow_size * math.sin(angle - arrow_angle)
                rw_x = ex - arrow_size * math.cos(angle + arrow_angle)
                rw_y = ey - arrow_size * math.sin(angle + arrow_angle)
                
                draw.line([(ex, ey), (lw_x, lw_y)], fill=color, width=line_width)
                draw.line([(ex, ey), (rw_x, rw_y)], fill=color, width=line_width)
                
        # 保存结果
        image.save(output_img_path, "JPEG", quality=95)
        return True
        
    except Exception as e:
        print(f"图像处理出错: {e}")
        return False

# ==========================================
# 3. 执行测试
# ==========================================
if __name__ == "__main__":
    # 替换为你实际的一条轨迹的文件夹路径
    TEST_TRAJ_DIR = "/data/zhanyirui/gui/android_in_the_zoo/test/general/GENERAL-1359994677477286277"
    # TEST_TRAJ_DIR = "/data/zhanyirui/gui/android_in_the_zoo/test/web_shopping/WEB_SHOPPING-97155151805722576"
    
    # 创建输出目录
    OUTPUT_DIR = "./demo_output"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    traj_path = Path(TEST_TRAJ_DIR)
    traj_id = traj_path.name
    
    # 找到 JSON 文件
    json_files = list(traj_path.glob("*.json"))
    if not json_files:
        print(f"在 {TEST_TRAJ_DIR} 下没有找到 JSON 文件！")
        exit()
        
    print(f"开始测试可视化轨迹: {traj_id}")
    steps_data = load_json(json_files[0])
    
    for step_idx, step in enumerate(steps_data):
        action_int = int(step.get("result_action_type", 0))
        print(f"\n[Step {step_idx}] 动作类型: {ACTION_MAP.get(action_int, 'UNKNOWN')}")
        
        # 拼接原图路径
        img_path = traj_path / f"{traj_id}_{step_idx}.png"
        
        if not img_path.exists():
            print(f"  警告: 找不到图片 {img_path}")
            continue
            
        # 拼接输出路径
        out_img_path = os.path.join(OUTPUT_DIR, f"annotated_{traj_id}_{step_idx}.jpg")
        
        # 绘制并保存
        draw_action_and_save(img_path, out_img_path, step)
        
    print(f"\n✅ 测试完成！请去 {OUTPUT_DIR} 文件夹查看画好蓝色标记的图片。")