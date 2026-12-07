import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'

from transformers import T5Tokenizer
from TextGUITrajectoryDataset import TextGUITrajectoryDataset
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from tqdm import tqdm

def check_token_length():
    print("⏳ 正在加载 Tokenizer 和数据集...")
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    
    # data_path = "/data/zhanyirui/gui/android_in_the_zoo/train"
    # dataset = TextGUITrajectoryDataset(original_root=data_path)
    
    # dataset_name = "android_in_the_zoo"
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
    
    max_len = 0
    total_len = 0
    overflow_512 = 0
    overflow_1024 = 0
    
    print("\n🔍 开始统计 Token 长度...")
    for item in tqdm(dataset):
        # 编码时不截断，获取真实的 Token 数量
        tokens = tokenizer.encode(item["input_prompt"], truncation=False)
        
        # print(item)
        # print(item["input_prompt"])
        
        # break
        
        length = len(tokens)
        
        max_len = max(max_len, length)
        total_len += length
        
        if length > 512:
            overflow_512 += 1
        if length > 1024:
            overflow_1024 += 1
            
    avg_len = total_len / len(dataset)
    
    print("\n" + "="*40)
    print("📊 Token 长度统计报告")
    print("="*40)
    print(f"样本总数: {len(dataset)}")
    print(f"平均 Token 长度: {avg_len:.1f}")
    print(f"最大 Token 长度: {max_len}")
    print(f"🔴 超过 512 Token 的比例: {overflow_512 / len(dataset) * 100:.2f}% ({overflow_512}条)")
    print(f"🔴 超过 1024 Token 的比例: {overflow_1024 / len(dataset) * 100:.2f}% ({overflow_1024}条)")
    print("="*40)

if __name__ == "__main__":
    check_token_length()