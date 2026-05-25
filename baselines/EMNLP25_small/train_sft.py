import torch
from datasets import load_dataset
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# 1. 加载转换好的数据集
dataset = load_dataset("json", data_files="qwen2_sft_dataset.jsonl", split="train")

# 2. 正确加载模型与 Processor
model_id = "/data/zhanyirui/LLM/Qwen2-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)

model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

# 3. LoRA 配置
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)
model = get_peft_model(model, peft_config)

# 4. 格式化数据
def format_chat_template(example):
    example["text"] = processor.apply_chat_template(example["messages"], tokenize=False)
    return example

dataset = dataset.map(format_chat_template)

# 5. SFTConfig 配置
sft_config = SFTConfig(
    output_dir="./qwen2-stage2-intent",
    per_device_train_batch_size=2, 
    gradient_accumulation_steps=1,
    learning_rate=2e-4, 
    num_train_epochs=2, 
    logging_steps=5,
    save_steps=20, 
    save_total_limit=3,
    bf16=True, 
    report_to="none",
    # 保留它在 Config 里
    dataset_text_field="text"
)

# 6. 启动 Trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=sft_config, 
    # 把 max_seq_length 移回 Trainer
    max_seq_length=2048 
)

print("🚀 开始微调 Qwen2-VL (纯文本意图融合)...")
trainer.train()

# 7. 保存最终权重
trainer.save_model("./qwen2-stage2-intent-final")
processor.save_pretrained("./qwen2-stage2-intent-final")
print("🎉 微调完成！")