# IntentSum 方法提纲

**IntentSum 依据动作类型和相邻屏幕的 OCR 文字变化，在同页交互时只记录新增或更新的文字，在滚动或换页时记录当前视图，从而压缩轨迹上下文，供小型文本模型推断用户意图。**

> IntentSum compresses GUI trajectories through action-guided OCR differencing, recording text changes within a page and the visible screen text after scrolling or a page transition so that a small text model can infer the user's overall intent.

## 正文提纲

1. **用动作引导页面差分，决定每一步需要记录多少屏幕内容。** 系统先记录初始屏幕，再结合动作类型和动作前后两屏的 OCR 文字及位置，判断如何描述这次更新。例如，点击展开菜单时，页面主体仍在原处，只需补记新出现的菜单项。若点击打开了新页面，前后两屏已找不到位置相近的相同正文，则重新记录当前屏幕文字。滚动也会改变可见范围，因此记录滚动后的视图。同页没有新增文字时，只记动作和“无新文字”，从而省去重复的屏幕内容。
2. **从压缩后的交互历史推断意图。** 按时间串联“初始屏幕 → 动作及页面更新”，用动作附近的 OCR 文字描述操作对象，用 3×2 区域词保留粗粒度布局。对 T5 或 FLAN-T5 做标准监督微调（SFT），从这段文本生成整段轨迹的意图摘要。
