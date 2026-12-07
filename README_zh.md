# IntentSum

IntentSum 通过**动作引导的 OCR 页面差分、3×2 布局和原生 TYPE 字符串**，将 GUI 交互轨迹转换成紧凑文本，再由轻量文本模型生成用户意图摘要，支持 AndroidControl、AitZ 和 MemGUI-3K。

从 [英文 README](README.md) 查看完整环境、数据、训练与评测步骤；从 [代码导航](docs/code_map.md) 找到核心实现。

## 最常用的入口

```bash
# 安装主环境后，恢复标注和固定划分
python tools/prepare_release_data.py

# 按 data/README.md 放好截图，并下载 models/flan-t5-base
OCR_PYTHON=/path/to/ocr/env/bin/python bash run.sh android_control ocr
bash run.sh android_control train

# 更换数据集
bash run.sh memgui3k train

# 只打印命令，检查配置
DRY_RUN=1 bash run.sh android_control train
```

训练默认使用 4096/500 token、seed 42、GPU 0、BF16、batch 4、梯度累积 2，并在训练结束后使用验证集选出的最佳模型生成测试预测。BiFact 单独按英文 README 配置 API 并评测，复用统一缓存。

全部实现位于 `intentsum/src`，主实验从根目录的 `run.sh` 启动。论文消融共用主实验的训练流程：

```bash
bash ablate.sh data-scale 10 train            # 数据量：10 / 25 / 50 / 100
bash ablate.sh layout none train         # 布局：none / 3x1 / 3x2 / 3x3
bash ablate.sh modules no_diff train     # 模块：no_diff / no_action / no_font
bash ablate.sh coordinates train         # 归一化数值坐标
```

消融使用 AndroidControl 的固定划分，结果通过 `intentsum/src/evaluate.py` 单独评测。具体实现见 [代码导航](docs/code_map.md)。

## 数据与模型

仓库包含三个数据集的压缩标注和固定划分。截图与模型权重按 [数据说明](data/README.md) 和英文 README 单独下载。训练产生的 checkpoint、缓存、预测和日志由 `.gitignore` 排除。
