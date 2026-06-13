from pathlib import Path
import argparse
import shutil
import subprocess
import sys

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "mushroom_data" / "data.yaml"
RUN_DIR = ROOT / "runs" / "detect" / "mush" / "yolov11n"
ANDROID_ASSETS = ROOT.parent / "mushroom_identify" / "app" / "src" / "main" / "assets"


def export_android_model(weights):
    best_model = YOLO(str(weights))
    best_model.val(data=str(DATA))
    if sys.version_info >= (3, 13):
        onnx_file = Path(best_model.export(format="onnx", imgsz=512, simplify=True))
        converter = ROOT / ".tflite-env" / "Scripts" / "onnx2tf.exe"
        if not converter.exists():
            raise RuntimeError("Python 3.13 requires the project .tflite-env Python 3.11 converter.")
        output_dir = onnx_file.with_name(onnx_file.stem + "_saved_model")
        subprocess.run(
            [str(converter), "-i", str(onnx_file), "-o", str(output_dir), "-v", "error"],
            check=True,
            cwd=ROOT,
        )
        exported = output_dir / (onnx_file.stem + "_float16.tflite")
    else:
        exported = Path(best_model.export(format="tflite", imgsz=512, half=True))

    ANDROID_ASSETS.mkdir(parents=True, exist_ok=True)
    destination = ANDROID_ASSETS / "mushroom.tflite"
    shutil.copy2(exported, destination)
    print("Android model copied to: {}".format(destination))


def train_and_export():
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(DATA),
        epochs=120,
        imgsz=512,
        batch=2,
        device=0,
        workers=2,
        cache=False,
        amp=True,
        patience=30,
        optimizer="auto",
        project="mush",
        name=RUN_DIR.name,
        exist_ok=True,
    )

    export_android_model(RUN_DIR / "weights" / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--weights", type=Path, default=RUN_DIR / "weights" / "best.pt")
    args = parser.parse_args()
    if args.export_only:
        export_android_model(args.weights)
    else:
        train_and_export()
