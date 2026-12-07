import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'

from transformers import T5Tokenizer
from TextGUITrajectoryDataset import TextGUITrajectoryDataset
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from tqdm import tqdm
from codecarbon import EmissionsTracker

# 1. 初始化追踪器（可指定项目名称）
tracker = EmissionsTracker(project_name="My_AI_Inference")

# 2. 开始追踪
tracker.start()

dataset_name = "Android-Control"
dataset_mode = "train"
data_path = f"/data/zhanyirui/gui/{dataset_name}/{dataset_mode}"
ocr_root = f"/data/zhanyirui/gui/{dataset_name}_ocr_results/{dataset_mode}"

if dataset_name == "android_in_the_zoo":
    temp = "aitz"
else:
    temp = "android_control"

# 实例化刚才写的纯文本 Dataset
dataset = OCRTextGUITrajectoryDataset(original_root=data_path, ocr_root=ocr_root, ocr_thresh=0.8, max_history_steps=5,top_k=10,dataset_mode=temp, compress_history=True)

# 4. 停止追踪并获取结果
emissions: float = tracker.stop()
print(f"本次运行产生了 {emissions:.4f} kg CO₂eq")