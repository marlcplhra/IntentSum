import os 
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'
import json
import argparse
from tqdm import tqdm
from openai import OpenAI

# ==========================================
# 1. API 配置 (在这里填入你的配置)
# ==========================================
API_KEY = "sk-2w7rgyhWBmzeFR5y9bB3Ba707a1344BeA894359c4f3f0414"
# 注意：很多中转 API 或者 vLLM 部署的服务，base_url 结尾通常需要带上 "/v1"
BASE_URL = "https://api.gpt.ge/v1"
# 替换为你实际调用的模型名称 (例如 "gemini-1.5-pro", "gpt-4o", "qwen-max" 等)
# MODEL_NAME = "gemini-1.5-pro" 
MODEL_NAME = "gpt-4o-2024-11-20" 

# 初始化 OpenAI 客户端
client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)

# ==========================================
# 2. 论文官方 Prompt [cite: 607-619]
# ==========================================
REFINE_PROMPT = """You are given a summary of a user trajectory and an inferred goals of the user.

Your task is to rewrite the inferred goal in a way that it only contains information that is present in the summaries.
Any information that is not present in the summaries should be removed.

Summaries: 
{combined_summaries}

Inferred goal: 
{gold_intent}

The output format should be a json object with the following format:
{{
    "facts_in_summaries": ["fact1", "fact2", ...],
    "facts_not_in_summaries": ["fact3", "fact4", ...],
    "rewritten_goal": "the rewritten goal in plain text"
}}"""

# ==========================================
# 3. 清洗逻辑
# ==========================================
def clean_labels(input_file, output_file):
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    refined_data = []
    
    # 支持断点续传
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as f:
            refined_data = json.load(f)
            
    processed_ids = {item["trajectory_id"] for item in refined_data}
    
    for item in tqdm(data, desc="Refining Labels"):
        traj_id = item["trajectory_id"]
        if traj_id in processed_ids:
            continue
            
        gold_intent = item["gold_intent"]
        step_summaries = item["step_summaries"]
        
        # 1. 拼接第一阶段生成的单步 summaries
        combined_summaries = ""
        for s in step_summaries:
            combined_summaries += f"Step {s['step_id']}:\n{s['summary']}\n\n"
            
        # 2. 构造 Prompt
        prompt = REFINE_PROMPT.format(
            combined_summaries=combined_summaries.strip(), 
            gold_intent=gold_intent
        )
        
        # 3. 调用 API 进行清洗
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                # 如果你的第三方 API 不支持 json_object 模式，可以将下面这行注释掉
                # 并在 prompt 里强调 "Output ONLY valid JSON"
                response_format={ "type": "json_object" }, 
                temperature=0.0
            )
            
            # 解析返回的 JSON 字符串
            result_text = response.choices[0].message.content
            result_json = json.loads(result_text)
            
            # 提取清洗后的 rewritten_goal
            item["refined_intent"] = result_json.get("rewritten_goal", gold_intent)
            item["refine_details"] = result_json 
            
            refined_data.append(item)
            
            # 实时落盘
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(refined_data, f, indent=4, ensure_ascii=False)
                
        except Exception as e:
            print(f"❌ 处理轨迹 {traj_id} 时出错: {e}")
            
    print(f"🎉 清洗完成！共得到 {len(refined_data)} 条高质量训练数据，保存在 {output_file}")

if __name__ == "__main__":
    # 执行清洗：输入是第一阶段的结果，输出是第二阶段的训练集
    clean_labels("./results/stage1_results_train.json", "./results/stage2_train_data.json")