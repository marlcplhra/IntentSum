# data_prep_sft.py
import json

# 论文 Figure 14 的官方 Prompt 
STAGE_2_SYSTEM_PROMPT = """You are given a summarized user journey, consisting of screen summaries that describe what the user saw on each screen and what they did. Your task is to analyze this journey and infer the user's intent.

Your output should be a concise description of the user's intent that includes:
1. **The user's primary goal:** What were they ultimately trying to achieve?
2. **All apps involved:** List every app used in the journey.
3. **Key actions:** Highlight specific actions within the summaries that reveal the intent (e.g., search queries, filter selections, options chosen). Avoid reporting purely navigational actions.

**Important Considerations:**
* **Complex Intents:** Longer journeys may involve evolving or multiple intents. Strive to identify the most plausible explanation for the user's actions, even if their initial goal shifted.
* **Conciseness:** Aim for 2-3 sentences that capture the essence of the intent.
* **Output Format:** "AppName; Intent description"

Your response should contain nothing but the output in the specified format. Do not add any additional text or explanations.

**Important: ALL information should be extracted from the summaries. Do NOT introduce any new information.**"""

def convert_to_sft_format(input_json, output_jsonl):
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    sft_dataset = []
    for item in data:
        # 跳过没有成功清洗的数据
        if "refined_intent" not in item:
            continue
            
        # 组装所有的 step summaries
        combined_summaries = ""
        for s in item["step_summaries"]:
            combined_summaries += f"Step {s['step_id']}:\n{s['summary']}\n\n"
            
        # 组装 Qwen 认识的 Chat 格式
        messages = [
            {"role": "system", "content": STAGE_2_SYSTEM_PROMPT},
            {"role": "user", "content": combined_summaries.strip()},
            {"role": "assistant", "content": item["refined_intent"]}
        ]
        
        sft_dataset.append({"messages": messages})
        
    # 保存为 JSONL 格式（SFTTrainer 最喜欢的格式）
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for entry in sft_dataset:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    print(f"✅ SFT 数据集已生成，共 {len(sft_dataset)} 条数据，保存至 {output_jsonl}")

if __name__ == "__main__":
    convert_to_sft_format("./results/stage2_train_data.json", "qwen2_sft_dataset.jsonl")