# GitHub 上传说明

建议继续使用 **https://github.com/marlcplhra/IntentSum**。项目仍然是 IntentSum，只是方法和数据集有较大更新；同一仓库中的新提交和旧版标签可以清楚区分这两版。只有改成一个独立命名、独立维护的新项目时，才有必要另建仓库。

这份本地目录从原仓库克隆，保留原有提交历史。旧版提交为 `c9207a45ff00a7e985c093f7ddb05951cb663820`，并以本地标签 `legacy-before-action-delta` 标记。新版作为后续普通提交整理，不需要删除远端仓库或强制推送。

## 从当前机器发布

在 `IntentSum_release` 目录运行：

```bash
git status
git log -2 --oneline
git remote -v

# 先发布旧版本标签，再发布新的 main；需要当前机器有 GitHub 写入凭证
git push origin refs/tags/legacy-before-action-delta
git push origin main
```

本次整理只做了本地准备，尚未执行这些 push 命令。如果远端在整理期间新增了提交，普通 push 会拒绝覆盖；先 `git fetch origin`、核对远端变化，再合并处理，不要使用 `--force`。

发布后，仓库首页就是新版说明；旧代码可从标签或原提交查看。可以在 GitHub 仓库 About 中填入：

> Lightweight user intent summarization from GUI trajectories with action-guided OCR differencing.

## 从压缩包在另一台机器发布

`IntentSum_release.zip` 只包含发布文件，不含 `.git`、恢复后的数据、运行结果或密钥。解压后不能直接复用上面的本地提交。若要保留历史，应先克隆原仓库，再把解压目录里的发布文件同步到工作树（保留 `.git`），检查差异后提交。不要把 ZIP 当作单个文件上传到仓库根目录代替源码。

数据标注以压缩文件提供，截图与权重单独按 README 下载；日常运行产生的文件已由 `.gitignore` 排除。
