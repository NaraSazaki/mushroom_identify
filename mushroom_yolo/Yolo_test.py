from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import platform
import random
import shutil
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "mushroom_data"
SOURCE_YAML = DATASET / "data.yaml"
DEFAULT_PT = ROOT / "runs" / "detect" / "mush" / "yolov11n" / "weights" / "best.pt"
DEFAULT_TFLITE = ROOT.parent / "mushroom_identify" / "app" / "src" / "main" / "assets" / "mushroom.tflite"
OUTPUT = ROOT / "test_results"
EVALUATION_DATASET = ROOT / "evaluation_dataset_50"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO models on at most 50 images.")
    parser.add_argument("--models", nargs="*", type=Path, help="Models to compare (.pt/.tflite).")
    parser.add_argument("--max-images", type=int, default=50, help="Maximum test images (1-50).")
    parser.add_argument("--min-images", type=int, default=30, help="Fill from validation if test is smaller.")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def label_for(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def prepare_test_subset(max_images: int, min_images: int, seed: int) -> tuple[Path, dict]:
    if not 1 <= max_images <= 50:
        raise ValueError("--max-images must be between 1 and 50")
    min_images = min(max(min_images, 1), max_images)
    rng = random.Random(seed)
    test_images = image_files(DATASET / "test" / "images")
    valid_images = image_files(DATASET / "valid" / "images")

    if len(test_images) >= max_images:
        selected = rng.sample(test_images, max_images)
        added_from_valid = 0
    else:
        selected = list(test_images)
        needed = min(min_images - len(selected), max_images - len(selected))
        if needed > 0:
            selected.extend(rng.sample(valid_images, min(needed, len(valid_images))))
        added_from_valid = len(selected) - len(test_images)

    subset = EVALUATION_DATASET
    if subset.exists():
        shutil.rmtree(subset)
    (subset / "images").mkdir(parents=True)
    (subset / "labels").mkdir()

    missing_labels = []
    for index, source in enumerate(selected):
        prefix = "test" if source in test_images else "valid_fill"
        new_stem = f"{index:03d}_{prefix}_{source.stem}"
        shutil.copy2(source, subset / "images" / f"{new_stem}{source.suffix.lower()}")
        label = label_for(source)
        if label.exists():
            shutil.copy2(label, subset / "labels" / f"{new_stem}.txt")
        else:
            missing_labels.append(str(source))

    source_config = yaml.safe_load(SOURCE_YAML.read_text(encoding="utf-8"))
    subset_yaml = subset / "data.yaml"
    subset_config = {
        "path": str(subset.resolve()),
        "train": "images",
        "val": "images",
        "test": "images",
        "nc": source_config["nc"],
        "names": source_config["names"],
    }
    subset_yaml.write_text(yaml.safe_dump(subset_config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    info = {
        "original_test_images": len(test_images),
        "selected_images": len(selected),
        "added_from_validation": added_from_valid,
        "missing_labels": missing_labels,
        "seed": seed,
    }
    return subset_yaml, info


def synchronize(device: str) -> None:
    if str(device) != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark(model: YOLO, images: list[Path], imgsz: int, conf: float, iou: float, device: str) -> dict:
    warmup = images[: min(3, len(images))]
    for image in warmup:
        model.predict(str(image), imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    synchronize(device)

    latencies_ms = []
    for image in images:
        start = time.perf_counter()
        model.predict(str(image), imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
        synchronize(device)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    total_seconds = sum(latencies_ms) / 1000
    ordered = sorted(latencies_ms)
    p95_index = max(0, int(len(ordered) * 0.95) - 1)
    return {
        "fps_end_to_end": len(images) / total_seconds,
        "latency_mean_ms": statistics.mean(latencies_ms),
        "latency_median_ms": statistics.median(latencies_ms),
        "latency_p95_ms": ordered[p95_index],
        "latency_min_ms": min(latencies_ms),
        "latency_max_ms": max(latencies_ms),
        "realtime_30_fps": len(images) / total_seconds >= 30,
    }


def metric_value(metrics, name: str, fallback: float = 0.0) -> float:
    value = getattr(metrics.box, name, fallback)
    return float(value() if callable(value) else value)


def evaluate_model(model_path: Path, data_yaml: Path, args: argparse.Namespace) -> dict:
    model_path = model_path.resolve()
    model = YOLO(str(model_path), task="detect")
    run_name = model_path.stem.replace(".", "_")
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        plots=True,
        project=str(OUTPUT / "ultralytics"),
        name=run_name,
        exist_ok=True,
        verbose=False,
        workers=0,
    )
    images = image_files(data_yaml.parent / "images")
    speed = benchmark(model, images, args.imgsz, args.conf, args.iou, args.device)
    precision = metric_value(metrics, "mp")
    recall = metric_value(metrics, "mr")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = {
        "model": str(model_path),
        "format": model_path.suffix.lower().lstrip("."),
        "size_mb": model_path.stat().st_size / (1024 * 1024),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "map50": metric_value(metrics, "map50"),
        "map50_95": metric_value(metrics, "map"),
        "validation_speed_ms": {key: float(value) for key, value in metrics.speed.items()},
    }
    result.update(speed)
    return result


def hardware_info(device: str) -> dict:
    gpu = None
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(int(device) if str(device).isdigit() else 0)
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": __import__("ultralytics").__version__,
        "opencv": cv2.__version__,
        "device_argument": str(device),
        "gpu": gpu,
    }


def write_outputs(results: list[dict], dataset_info: dict, args: argparse.Namespace) -> None:
    OUTPUT.mkdir(exist_ok=True)
    payload = {
        "tested_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "conditions": {
            "task": "object detection",
            "image_size": args.imgsz,
            "batch": args.batch,
            "confidence_threshold": args.conf,
            "iou_threshold": args.iou,
            "hardware": hardware_info(args.device),
        },
        "dataset": dataset_info,
        "results": results,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fields = list(dict.fromkeys(key for result in results for key in result))
    with (OUTPUT / "model_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in row.items()})

    hardware = payload["conditions"]["hardware"]
    lines = [
        "# YOLO 模型實測報告",
        "",
        "## 測試條件",
        "",
        f"- 測試時間：{payload['tested_at']}",
        f"- 資料集：`mushroom_data/test`；原有 {dataset_info['original_test_images']} 張，固定種子抽樣 {dataset_info['selected_images']} 張",
        f"- 驗證集補入：{dataset_info['added_from_validation']} 張（只有原測試集不足時才補入）",
        f"- 輸入尺寸：{args.imgsz} x {args.imgsz}；batch={args.batch}；conf={args.conf}；IoU={args.iou}",
        f"- 執行裝置：{hardware['gpu'] or 'CPU'}；PyTorch {hardware['torch']}；Ultralytics {hardware['ultralytics']}",
        "- FPS/Latency：逐張讀取影像並完成前處理、模型推論、NMS 與結果回傳的端到端時間；先暖機 3 張。",
        "",
        "## 效能、正確率與規格比較",
        "",
        "| 模型 | 格式 | 大小 (MB) | Precision | Recall | F1 | mAP@50 | mAP@50:95 | FPS | 平均延遲 (ms) | P95 延遲 (ms) | 30 FPS 即時 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    successful = [row for row in results if "error" not in row]
    failed = [row for row in results if "error" in row]
    for row in successful:
        lines.append(
            f"| {Path(row['model']).name} | {row['format']} | {row['size_mb']:.2f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | "
            f"{row['map50']:.4f} | {row['map50_95']:.4f} | {row['fps_end_to_end']:.2f} | "
            f"{row['latency_mean_ms']:.2f} | {row['latency_p95_ms']:.2f} | "
            f"{'是' if row['realtime_30_fps'] else '否'} |"
        )
    if failed:
        lines.extend(["", "## 未完成比較的模型", ""])
        for row in failed:
            lines.append(f"- `{Path(row['model']).name}`：{row['error']}")
    lines.extend(
        [
            "",
            "> 注意：若補入驗證集影像，該數據只能作工程壓力測試，不能視為完全獨立的泛化能力證明。本次若補入數為 0，則全部為原始測試集影像。",
            "",
            "## 問題、除錯過程與解法",
            "",
            "| 類型 | 問題 | 原因分析 | 嘗試方法 | 最後解法 | 改善結果 |",
            "|---|---|---|---|---|---|",
            "| 資料集 | 要求測試上限 50 張，但原測試集可能多於或少於此數量 | 全部測試會不符合規格；直接重複影像則會讓準確率失真 | 檢查 test/valid 的影像與標註配對 | 多於 50 張時固定種子抽樣；不足最低張數時才從 valid 複製影像與標註 | 每次可重現，且不超過 50 張；報告會揭露補入數量 |",
            "| 資料集 | 評估時出現 box 與 segment 數量不一致警告（本次 214 boxes、9 segments） | 少數標註檔混入 segmentation polygon 格式，但目前專題是 detection 模型 | 檢查 Ultralytics 警告與標註欄位數量 | 本次由 Ultralytics 忽略 polygon、統一以 bounding box 評估；後續應在資料源統一標註格式 | 避免評估中斷，但混合標註仍是需清理的資料品質限制 |",
            "| 整合 | 系統預設 `python` 指向 Python 2.7，無法匯入 PyTorch/Ultralytics | PATH 中舊版 Python 優先 | 測試 Python Launcher、獨立 Python 與虛擬環境 | 使用已安裝 YOLO 套件的 Anaconda Python 執行 | 可載入 GPU 版 PyTorch 並完成同環境實測 |",
            "| 效能 | 第一次推論通常比後續慢，直接平均會低估穩態 FPS | CUDA kernel、模型與後端需要初始化 | 比較冷啟動與連續推論時間 | 正式計時前先暖機 3 張，並同步 CUDA | FPS 與平均/P95 latency 更接近穩態表現 |",
            "| 整合 | `.pt` 與 Android `.tflite` 的後端不同 | TFLite 可能在首次執行建立 interpreter，且桌機後端不代表手機速度 | 在相同影像、尺寸與門檻下分別測試 | 同一程式輸出兩種格式的大小、準確率與速度 | 可量化部署轉換是否造成準確率或效能差異 |",
            "| 影像辨識 | 光線不足、背景複雜或菇體遮擋可能造成漏檢與誤檢 | 訓練資料的場景與實際拍攝條件分布不同 | 查看 confusion matrix、PR/F1 曲線及錯誤樣本 | 增加低光、複雜背景、不同距離與遮擋資料，重新標註後再訓練 | 預期提升 Recall 與 mAP；需以新增的獨立測試集再次量測，不能虛報改善值 |",
            "",
            "## 指標說明",
            "",
            "- Precision：預測為目標的框中，有多少是正確的。",
            "- Recall：真實目標中，有多少被模型找出。",
            "- F1-score：Precision 與 Recall 的調和平均。",
            "- mAP@50：IoU=0.50 時各類別 AP 的平均。",
            "- mAP@50:95：IoU 0.50 到 0.95（間隔 0.05）的平均，標準較嚴格。",
        ]
    )
    (OUTPUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    models = args.models or [DEFAULT_PT, DEFAULT_TFLITE]
    models = [Path(model) for model in models if Path(model).exists()]
    if not models:
        raise FileNotFoundError("No model found. Pass one or more paths with --models.")

    OUTPUT.mkdir(exist_ok=True)
    data_yaml, dataset_info = prepare_test_subset(args.max_images, args.min_images, args.seed)
    if dataset_info["missing_labels"]:
        raise FileNotFoundError(f"Missing labels: {dataset_info['missing_labels']}")

    results = []
    for model_path in models:
        print(f"\nEvaluating: {model_path}")
        if model_path.suffix.lower() == ".tflite" and importlib.util.find_spec("tensorflow") is None:
            error = "桌機環境未安裝 TensorFlow，無法載入 TFLite；Android 端速度需另以實機量測。"
            print(f"Skipped {model_path}: {error}")
            results.append({
                "model": str(model_path.resolve()),
                "format": "tflite",
                "size_mb": model_path.stat().st_size / (1024 * 1024),
                "error": error,
            })
            continue
        try:
            results.append(evaluate_model(model_path, data_yaml, args))
        except Exception as error:
            print(f"Skipped {model_path}: {error}")
            results.append({
                "model": str(model_path.resolve()),
                "format": model_path.suffix.lower().lstrip("."),
                "size_mb": model_path.stat().st_size / (1024 * 1024),
                "error": str(error),
            })

    successful = [result for result in results if "error" not in result]
    if not successful:
        raise RuntimeError(f"All model evaluations failed: {results}")
    write_outputs(results, dataset_info, args)
    print(f"\nDone. Report: {OUTPUT / 'REPORT.md'}")


if __name__ == "__main__":
    main()
