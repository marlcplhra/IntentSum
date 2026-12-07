import os 
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'
# os.environ['all_proxy'] = 'socks5://127.0.0.1:1239' 
import json
import math
import fcntl
import hashlib
import tempfile
import threading
from pathlib import Path
from openai import OpenAI

# ==========================================
# 1. 配置参数 (请在此处修改为你的实际配置)
# ==========================================
API_KEY = "<your_api_key>"
BASE_URL = "<your_base_url>"  # 如果使用中转或其他兼容服务，请修改此处
MODEL_NAME = "gpt-4o-2024-11-20" # 推荐使用 gpt-4o 以保证复杂指令的遵循能力

# Prefer private environment configuration while preserving existing local settings.
API_KEY = os.environ.get("BIFACT_API_KEY") or os.environ.get("OPENAI_API_KEY") or API_KEY
BASE_URL = os.environ.get("BIFACT_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or BASE_URL
MODEL_NAME = os.environ.get("BIFACT_MODEL") or MODEL_NAME
client = None
client_lock = threading.Lock()


def request_parameters() -> dict:
    """Return the effective, non-secret API options used by both judge stages."""
    is_sol = MODEL_NAME == "gpt-6.1-sol" or MODEL_NAME.startswith("gpt-6.1-sol-")
    temperature = os.environ.get("BIFACT_TEMPERATURE", "omit" if is_sol else "0").strip().lower()
    parameters = {"model": MODEL_NAME}
    if temperature != "omit":
        value = float(temperature)
        if not math.isfinite(value) or not 0 <= value <= 2:
            raise ValueError("BIFACT_TEMPERATURE must be finite and between 0 and 2, or 'omit'")
        if is_sol:
            raise ValueError("gpt-6.1-sol does not support temperature; set BIFACT_TEMPERATURE=omit")
        parameters["temperature"] = value
    effort = os.environ.get("BIFACT_REASONING_EFFORT", "medium" if is_sol else "").strip().lower()
    if effort:
        if effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("Invalid BIFACT_REASONING_EFFORT")
        if is_sol and effort in {"none", "minimal"}:
            raise ValueError("gpt-6.1-sol reasoning effort must be low, medium, high, xhigh, or max")
        parameters["reasoning_effort"] = effort
    seed = os.environ.get("BIFACT_SEED", "").strip()
    if seed:
        value = int(seed)
        if not -(2 ** 63) <= value < 2 ** 63:
            raise ValueError("BIFACT_SEED must be an int64")
        parameters["seed"] = value
    return parameters


def get_client() -> OpenAI:
    """Initialize once and reject placeholder credentials before sending requests."""
    global client
    if client is None:
        with client_lock:
            if client is None:
                for name, value in (("BIFACT_API_KEY", API_KEY), ("BIFACT_BASE_URL", BASE_URL)):
                    if not value or value.strip().lower().startswith(("<your", "your_", "your-")):
                        raise ValueError(f"Configure {name} in your terminal before running BiFact")
                client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return client

# ==========================================
# 2. Prompt 定义 (基于 Bi-Fact 论文附录)
# ==========================================

# Part 1: 分解标准意图的 Prompt
SYSTEM_PROMPT = "You are a precise and analytical evaluator. Follow the instructions strictly."

PROMPT_PART_1 = """Your task is to break down the given sentence into a list of facts.
Each fact should be a single atomic piece of information.
Line break between facts, no need to finish with a period.

Example:
Sentence: I went to the concert with my husband and 2 kids.
Facts:
I went to the concert
with my husband
with 2 kids

Example 2:
Sentence: Purchase a one-way ticket from NYC to LAX on Delta Airlines.
Facts:
Purchase a ticket
ticket is one-way
departs from NYC
arrives at LAX
airline is Delta Airlines

Sentence: {gold_intent}
Facts:"""

# Part 2: 双向评估的 Prompt
PROMPT_PART_2 = """You're given an expert annotation, a predicted sentence, and a list of expert atomic facts derived from the expert annotation. Your task involves three stages:

Stage 1: Factoring the Predicted Sentence
Break down the predicted sentence into a list of predicted atomic facts, following these guidelines:
- Each fact should be a single piece of information expressed as a standalone sentence.
- Each fact should contain only one key concept, such as an action, an object, or a property.
- Break down complex facts into their simplest components.
- Ensure that each fact is as granular as possible and cannot be broken down further.
- Do not use conjunctions like "and" or connecting phrases like "it has".
- Use line breaks between facts.
- No need to finish with a period.

Stage 2: Expert Fact Coverage
For each expert fact, determine if it is present in the predicted sentence, considering synonyms, paraphrases, alternative expressions, user intent, and implicit information. If a predicted fact includes a prerequisite to an expert fact, consider the expert fact covered. Avoid making assumptions about specific items being included in general categories or sets unless explicitly stated.

Stage 3: Predicted Fact Accuracy
For each predicted fact, determine if it aligns with the expert annotation, considering synonyms, paraphrases, alternative expressions, user intent, and implicit information. If a predicted fact includes a prerequisite to an expert fact, consider the predicted fact as correct (C). Avoid making assumptions about specific items being included in general categories or sets unless explicitly stated.

JSON Output Structure:
{{
  "expert_fact_coverage": [
    {{
      "fact": "expert fact 1",
      "reasoning": "reasoning for why this fact is covered or not...",
      "label": "C" 
    }}
  ],
  "predicted_fact_accuracy": [
    {{
      "fact": "predicted fact 1",
      "reasoning": "reasoning for why this fact is correct or missing...",
      "label": "M"
    }}
  ]
}}

Where the "label" can be:
- C (Correct): The fact is correctly covered/present in the predicted sentence/expert annotation.
- M (Missing): The fact is not covered/present in the predicted sentence/expert annotation, or it includes details not present in the predicted sentence/expert annotation.

Important:
When generating the JSON output, ensure that all double quotes within string values are properly escaped using a backslash (\). Output ONLY valid JSON.

Expert Annotation: {gold_intent}
Predicted Sentence: {predicted_intent}
Expert Facts: {expert_facts_list}
"""

# ==========================================
# 3. 核心功能函数
# ==========================================

def call_llm(prompt: str, expect_json: bool = False) -> str:
    """调用大模型接口"""
    try:
        kwargs = {
            **request_parameters(),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
        }
        
        # 如果需要 JSON 格式输出，开启 JSON Mode
        if expect_json:
            kwargs["response_format"] = { "type": "json_object" }

        response = get_client().chat.completions.create(**kwargs)
        return response.choices[0].message.content

    except Exception as e:
        raise RuntimeError(f"API 调用失败 ({type(e).__name__}): {e}") from e


def gold_fact_cache_metadata() -> dict:
    """Share Gold facts across runs with the same decomposition settings."""
    profile = {
        "version": 1,
        "request_parameters": request_parameters(),
        "endpoint_sha256": hashlib.sha256(BASE_URL.encode("utf-8")).hexdigest(),
        "prompt_sha256": hashlib.sha256(PROMPT_PART_1.encode("utf-8")).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
    }
    profile_hash = hashlib.sha256(json.dumps(
        profile, ensure_ascii=False, sort_keys=True,
    ).encode("utf-8")).hexdigest()
    default_root = Path(__file__).resolve().parents[1] / "cache" / "bifact_gold_facts"
    root = Path(os.environ.get("BIFACT_GOLD_CACHE_DIR") or default_root).expanduser().resolve()
    return {"directory": str(root / profile_hash), "decomposition": profile}


def get_gold_facts(gold_intent: str) -> list[str]:
    """Load cached facts, or decompose once and persist atomically under a per-Gold lock."""
    metadata = gold_fact_cache_metadata()
    directory = Path(metadata["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    gold_hash = hashlib.sha256(gold_intent.encode("utf-8")).hexdigest()
    path = directory / f"{gold_hash}.json"

    # Separate file opens use independent flock locks, including within one process.
    # Hold only this Gold's lock during the API call; other Golds remain concurrent.
    with path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            try:
                with path.open(encoding="utf-8") as handle:
                    record = json.load(handle)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Gold 事实缓存读取失败: {path}") from exc
            facts = record.get("gold_facts") if isinstance(record, dict) else None
            if (not isinstance(facts, list) or not facts
                    or not all(isinstance(fact, str) and fact.strip() for fact in facts)
                    or record.get("gold_intent") != gold_intent
                    or record.get("decomposition") != metadata["decomposition"]):
                raise ValueError(f"Gold 事实缓存内容无效: {path}")
            return facts

        raw = call_llm(PROMPT_PART_1.format(gold_intent=gold_intent), expect_json=False)
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("标准事实为空，不写入缓存")
        facts = [fact.strip() for fact in raw.split('\n') if fact.strip()]
        record = {"gold_intent": gold_intent, "gold_facts": facts,
                  "decomposition": metadata["decomposition"]}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=directory,
                    prefix=f".{gold_hash}.", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(record, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return facts


def evaluate_bifact(gold_intent: str, predicted_intent: str) -> dict:
    """执行 Bi-Fact 评估的完整流程"""
    # print(f"正在分析...\n标准意图: {gold_intent}\n预测意图: {predicted_intent}\n")
    
    # --- 步骤 1: 拆解标准意图 (Gold Intent) ---
    try:
        expert_facts_list = get_gold_facts(gold_intent)
    except Exception as exc:
        return {"error": f"步骤 1: 获取标准事实失败: {exc}"}
    # print(f"[阶段1完成] 提取出的标准事实: {expert_facts_list}")

    # --- 步骤 2: 双向评估 (Recall & Precision) ---
    prompt_2 = PROMPT_PART_2.format(
        gold_intent=gold_intent,
        predicted_intent=predicted_intent,
        expert_facts_list=json.dumps(expert_facts_list, ensure_ascii=False)
    )
    try:
        evaluation_result_raw = call_llm(prompt_2, expect_json=True)
    except Exception as exc:
        return {"error": f"步骤 2: 双向评估失败: {exc}"}
    
    if not evaluation_result_raw:
        return {"error": "步骤 2: 双向评估失败"}

    # 解析 JSON
    try:
        clean_json = evaluation_result_raw.strip("`").removeprefix("json").strip()
        eval_data = json.loads(clean_json)
    except json.JSONDecodeError:
        return {"error": "步骤 2: 解析模型返回的 JSON 失败", "raw_output": evaluation_result_raw}

    # --- 步骤 3: 计算得分 ---
    expert_coverage = eval_data.get("expert_fact_coverage", [])
    predicted_accuracy = eval_data.get("predicted_fact_accuracy", [])
    
    # 计算 Recall
    recall_correct = sum(1 for item in expert_coverage if item.get("label") == "C")
    recall_total = len(expert_coverage)
    recall = recall_correct / recall_total if recall_total > 0 else 0.0
    
    # 计算 Precision
    precision_correct = sum(1 for item in predicted_accuracy if item.get("label") == "C")
    precision_total = len(predicted_accuracy)
    precision = precision_correct / precision_total if precision_total > 0 else 0.0
    
    # 计算 F1
    f1 = 0.0
    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
        
    return {
        "gold_facts": expert_facts_list,
        "metrics": {
            "recall": round(recall, 3),
            "precision": round(precision, 3),
            "f1_score": round(f1, 3)
        },
        "evaluation_details": eval_data
    }

# ==========================================
# 4. 测试运行
# ==========================================
if __name__ == "__main__":
    # 使用论文中提到的测试用例
    gold = "Clear all items from cart on ebay.com. Add bose soundlink to the cart on ebay.com"
    pred = "Add bose soundlink to the cart on ebay"
    
    result = evaluate_bifact(gold_intent=gold, predicted_intent=pred)
    
    if "error" in result:
        print("评估出错:", result["error"])
    else:
        print("\n=== 评估结果 ===")
        print(f"Recall:    {result['metrics']['recall']}")
        print(f"Precision: {result['metrics']['precision']}")
        print(f"F1 Score:  {result['metrics']['f1_score']}")
        print("\n详细推理:")
        print(json.dumps(result['evaluation_details'], indent=2, ensure_ascii=False))
