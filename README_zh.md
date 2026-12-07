# IntentSum

当前公开版整理自 `intentsum/new_10_30`，默认方法为 **v3 页面差分 + 3×2 布局 + 原生 TYPE 字符串**，代码中的名称是 `action_delta_v3_grid2_type`。支持 AndroidControl、AitZ 和新增的 MemGUI-3K。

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

训练默认使用最终方法、4096/500 token、seed 42、GPU 0、BF16、batch 4、梯度累积 2，并在训练结束后使用验证集选出的最佳模型生成测试预测。BiFact 单独按英文 README 配置 API 并评测，复用统一缓存。

数据规模、布局、模块、精细坐标消融统一从 `ablate.sh` 启动，详见 [消融说明](docs/experiments.md)。原始目录层级保留，是为了兼容现有导入路径和冻结源码哈希；日常使用只需根目录的两个入口。

## 发布范围

包含主流程、三个数据集的压缩标注、固定划分及四类主要消融。图片、模型、checkpoint、缓存、预测、分数、日志及本机密钥不在发布包中。

原工作区中的探索性实验、视觉补充和 decoder 替换实验仍保留在原目录及已有的完整导出中，没有迁入这份精简公开目录。旧 GitHub 版本及旧 baseline 可从原提交 `c9207a45ff00a7e985c093f7ddb05951cb663820` 找回。

上传继续使用原仓库地址，具体步骤见 [GitHub 上传说明](docs/github_upload_zh.md)。
