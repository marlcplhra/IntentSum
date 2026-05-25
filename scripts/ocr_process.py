import os
import json
import time
import argparse
from pathlib import Path
from tqdm import tqdm
from paddleocr import PaddleOCR


def scan_aitw(root_path, subset):
    """AitW (android_in_the_zoo) 目录结构: split/category/trajectory/"""
    sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
    all_traj_dirs = []
    for sub in sub_dirs:
        sub_dir_path = root_path / sub
        if not sub_dir_path.exists():
            continue
        for traj_dir in sub_dir_path.iterdir():
            if traj_dir.is_dir():
                all_traj_dirs.append(traj_dir)
    return all_traj_dirs[:subset] if subset else all_traj_dirs


def scan_android_control(root_path, subset):
    """Android-Control 目录结构: split/episode/ (无类别子目录)"""
    all_traj_dirs = []
    if not root_path.exists():
        return all_traj_dirs
    for traj_dir in root_path.iterdir():
        if traj_dir.is_dir():
            all_traj_dirs.append(traj_dir)
    return all_traj_dirs[:subset] if subset else all_traj_dirs


# ==========================================
# 1. 主干流程 (目录遍历 & OCR 处理)
# ==========================================
def main(args):
    root_path = Path(args.dataset_root)
    output_root = Path(args.output_dir)

    print(f"🚀 初始化 PaddleOCR (置信度阈值: {args.ocr_thresh})...")
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_rec_score_thresh=args.ocr_thresh,
        text_det_box_thresh=0.3,
        lang='en',
        ocr_version='PP-OCRv5'
    )

    # 根据数据集类型扫描轨迹
    if args.dataset == 'android_control':
        # Android-Control: dataset_root 直接就是某个 split 目录 (train/validation/test)
        all_traj_dirs = scan_android_control(root_path, args.subset)
    else:
        # AitW (默认): dataset_root 是 split 目录，下有 category 子目录
        all_traj_dirs = scan_aitw(root_path, args.subset)

    print(f"🔍 数据集目录: {root_path}")
    print(f"🎯 待处理轨迹总数: {len(all_traj_dirs)}")

    # ==========================================
    # 2. 逐条轨迹处理 (带进度条 & 断点续传)
    # ==========================================
    pbar = tqdm(all_traj_dirs, desc="OCR 处理进度", unit="traj")
    for traj_dir in pbar:
        traj_id = traj_dir.name
        sub_dir_name = traj_dir.parent.name
        
        # android_control 的 episode 直接在 split 目录下，sub_dir_name 就是 split 名，
        # 已经通过 dataset_name 追加过了，不需要再加一层
        if args.dataset == 'android_control':
            out_traj_dir = output_root / traj_id
        else:
            out_traj_dir = output_root / sub_dir_name / traj_id

        png_files = sorted(traj_dir.glob("*.png"))
        if not png_files:
            continue

        # 断点续传: 输出目录已有足够 json 则跳过
        if out_traj_dir.exists():
            existing_jsons = list(out_traj_dir.glob("*.json"))
            if len(existing_jsons) >= len(png_files):
                continue

        out_traj_dir.mkdir(parents=True, exist_ok=True)

        for img_path in png_files:
            try:
                t0 = time.time()
                result = ocr.predict(input=str(img_path))
                for res in result:
                    res.save_to_img(str(out_traj_dir))
                    res.save_to_json(str(out_traj_dir))
                elapsed = round(time.time() - t0, 3)

                # 往 OCR 结果 JSON 里追加耗时字段
                stem = img_path.stem  # e.g. GENERAL-xxx_0
                json_path = out_traj_dir / f"{stem}_res.json"
                if json_path.exists():
                    with open(json_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    data["ocr_time_seconds"] = elapsed
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)

            except Exception as e:
                print(f"\n⚠️ 处理图片 {img_path} 时出错: {e}")

    print(f"🎉 全部 OCR 处理结束！镜像结果保存在: {output_root}")


# ==========================================
# 3. 参数解析
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Trajectory Images and Run OCR")
    parser.add_argument("--dataset", type=str, default="aitw",
                        choices=["aitw", "android_control"],
                        help="数据集类型: aitw (android_in_the_zoo) 或 android_control")
    parser.add_argument("--dataset_root", type=str,
                        default="/data/zhanyirui/gui/android_in_the_zoo/train",
                        help="原始数据集根目录")
    parser.add_argument("--output_dir", type=str,
                        default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results",
                        help="OCR 结果保存的根目录")
    parser.add_argument("--subset", type=int, default=None,
                        help="仅抽取前 N 条轨迹做测试")
    parser.add_argument("--ocr_thresh", type=float, default=0.9,
                        help="OCR 文本识别的置信度过滤阈值")
    parser.add_argument("--gpu", type=int, default=0,
                        help="使用的 GPU 编号 (默认 0)")

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # 动态追加数据集名到输出目录，避免不同数据集结果混淆
    dataset_name = os.path.basename(os.path.normpath(args.dataset_root))
    args.output_dir = os.path.join(args.output_dir, dataset_name)

    main(args)