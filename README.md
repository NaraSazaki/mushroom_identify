# Mushroom Identify - Android 蘑菇毒性辨識

本專題將蘑菇影像辨識模型部署至 Android 手機，使用者不需要先知道蘑菇的學名，只要透過手機相機或選取相簿圖片，即可辨識畫面中的蘑菇並顯示「可食用（edible）」或「有毒（poisonous）」及模型信心分數。

> [!WARNING]
> 本專案僅供研究、教學與技術展示，辨識結果可能受到光線、拍攝角度、影像品質及資料集範圍影響。請勿僅依賴本 App 判斷野生蘑菇是否可以食用；誤食野生蘑菇可能造成嚴重中毒或死亡。如有疑問，請諮詢專業真菌學家或相關單位。

## 1. 專題簡介

野外蘑菇種類繁多，一般使用者往往難以透過學名或外觀判斷其毒性。本專題以 YOLO11n 訓練蘑菇物件偵測模型，再將模型轉換成 TensorFlow Lite 格式部署至 Android 裝置，讓模型能直接在手機端離線執行。

主要功能：

- 使用 CameraX 取得相機畫面並進行即時辨識
- 從手機相簿選擇圖片進行辨識
- 顯示蘑菇位置、類別與信心分數
- 以綠色框標示可食用蘑菇，以紅色框標示有毒蘑菇
- 模型在裝置端執行，不需要將照片上傳至伺服器

## 2. 系統需求

- Android 7.0（API 24）以上的手機或模擬器
- 裝置相機（相簿圖片辨識不需要相機）
- 建議至少 4 GB RAM
- 建置專案需要 JDK 11
- 訓練模型建議使用支援 CUDA 的 NVIDIA GPU

## 3. 硬體與軟體環境

### Android App

| 項目 | 規格 |
| --- | --- |
| 開發工具 | Android Studio |
| 開發語言 | Java 11 |
| Minimum SDK | API 24 |
| Compile / Target SDK | API 35 |
| 相機框架 | CameraX 1.3.2 |
| 推論框架 | TensorFlow Lite 2.17.0 |
| 推論加速 | CPU / XNNPACK，2 至 4 threads |

### 模型訓練

| 項目 | 規格 |
| --- | --- |
| 語言 | Python 3.10 或 3.11（建議） |
| 訓練框架 | Ultralytics YOLO |
| 基礎模型 | YOLO11n |
| 輸入尺寸 | 512 x 512 |
| 訓練週期 | 120 epochs |
| Batch size | 2 |
| 匯出格式 | FP16 TensorFlow Lite |

## 4. 安裝方式

1. Clone 本專案：

   ```bash
   git clone https://github.com/NaraSazaki/mushroom_identify.git
   cd mushroom_identify/mushroom_identify
   ```

2. 將訓練並匯出的模型命名為 `mushroom.tflite`，放到：

   ```text
   app/src/main/assets/mushroom.tflite
   ```

3. 使用 Android Studio 開啟專案並等待 Gradle Sync 完成。

4. 連接 Android 手機，或在 Device Manager 建立 API 24 以上的模擬器。

5. 按下 Android Studio 的 **Run** 安裝並啟動 App。

也可以在 Windows PowerShell 使用 Gradle Wrapper 建置 Debug APK：

```powershell
.\gradlew.bat :app:assembleDebug
```

APK 產生位置：

```text
app/build/outputs/apk/debug/app-debug.apk
```

## 5. 執行方式

1. 啟動 App。
2. 選擇「相機辨識」或「選擇圖片」。
3. 第一次使用相機時，允許 App 取得相機權限。
4. 將蘑菇置於畫面中，系統會顯示辨識框、毒性類別及信心分數。
5. 相機模式會額外顯示即時推論 FPS。

## 6. 資料集說明

資料集透過 [Roboflow Universe](https://universe.roboflow.com/shollow/mushroom-e8f6k-m3chs/dataset/1) 蒐集、標註與匯出，格式為 YOLO Object Detection。

| 資料分割 | 圖片數量 |
| --- | ---: |
| Training | 543 |
| Validation | 154 |
| Test | 78 |
| **總計** | **775** |

辨識類別：

- `edible`：可食用蘑菇
- `poisonous`：有毒蘑菇

Roboflow 專案資訊：

- Workspace：`shollow`
- Project：`mushroom-e8f6k-m3chs`
- Version：1
- License：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 7. 模型或演算法說明

本專案採用 YOLO11n 物件偵測模型，同時預測蘑菇的位置及毒性類別。訓練完成後，將最佳權重轉換成 FP16 TensorFlow Lite 模型供 Android App 使用。

App 的推論流程：

1. 取得相機影格或相簿圖片。
2. 將圖片縮放至模型輸入尺寸並正規化至 0 至 1。
3. 使用 TensorFlow Lite 與 XNNPACK 在手機 CPU 執行推論。
4. 過濾信心分數低於 0.35 的結果。
5. 使用 Non-Maximum Suppression（NMS）移除重疊框，IoU threshold 為 0.45。
6. 最多顯示 20 個辨識結果。

模型訓練與匯出程式位於另一個訓練目錄 `mushroom_yolo/Yolo_train.py`。執行方式：

```powershell
python Yolo_train.py
```

若已有 `best.pt`，可只進行驗證及 TFLite 匯出：

```powershell
python Yolo_train.py --export-only --weights "runs/detect/mush/yolov11n/weights/best.pt"
```

## 8. 測試結果

目前訓練紀錄中，mAP50 最高的 epoch 為第 108 個 epoch：

| 指標 | 結果 |
| --- | ---: |
| Precision | 0.6463 |
| Recall | 0.6018 |
| mAP50 | 0.6180 |
| mAP50-95 | 0.3373 |

第 120 個 epoch 的最終驗證結果：

| 指標 | 結果 |
| --- | ---: |
| Precision | 0.6477 |
| Recall | 0.5939 |
| mAP50 | 0.6064 |
| mAP50-95 | 0.3284 |

> 上述結果來自 Validation set。後續可增加不同環境、光線與拍攝角度的資料，並使用獨立 Test set 進行完整評估，以提升模型的泛化能力與安全性。

## 9. Demo 影片

Demo 影片：[請替換為 YouTube 或 Google Drive 影片連結](https://www.youtube.com/)

<!-- 也可以將預覽圖放入 docs/demo-thumbnail.jpg，再使用下方格式：
[![Demo Video](docs/demo-thumbnail.jpg)](YOUR_DEMO_VIDEO_URL)
-->

## 10. Team Members

| 姓名 | 負責項目 |
| --- | --- |
| `<請填寫姓名>` | 資料蒐集、模型訓練、Android App 開發 |

## 專案結構

```text
mushroom_identify/
├── mushroom_identify/            # Android App 專案
│   ├── app/
│   │   ├── src/main/assets/      # TensorFlow Lite 模型
│   │   ├── src/main/java/        # Android Java 程式碼
│   │   └── src/main/res/         # 介面、圖片與字串資源
│   ├── gradle/                   # Gradle Wrapper 設定
│   ├── build.gradle
│   └── settings.gradle
├── mushroom_yolo/                # YOLO 訓練、資料集與測試成果
└── README.md
```

## 致謝

- [Roboflow](https://roboflow.com/)：資料集管理、標註與匯出
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)：模型訓練與匯出
- [TensorFlow Lite](https://www.tensorflow.org/lite)：Android 裝置端推論
- [Android CameraX](https://developer.android.com/media/camera/camerax)：相機預覽與影像分析
