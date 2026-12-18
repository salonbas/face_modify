# 人臉驗證實驗台

相機、選圖、影像處理、實際軟體比對和品質量測在 Mac、Windows 使用同一個網頁與本機服務。ESP32-S3 是可選的第二條路徑。展台的分數來自當次驗證。

## Mac 開發

在 repo 根目錄用 Python 3.12 建立展台環境，並啟動服務。

```sh
python3.12 -m venv Yuan/booth-demo/.venv
Yuan/booth-demo/.venv/bin/python -m pip install -r Yuan/booth-demo/requirements-mac.txt
Yuan/booth-demo/.venv/bin/python -B Yuan/booth-demo/server.py
```

在 Chrome 開啟 [本機展台](http://127.0.0.1:8765/)，按「開啟相機」，允許這個 localhost 網址使用相機。若曾拒絕相機權限，可從 Chrome 網站設定及 macOS 的「隱私權與安全性 → 相機」確認。相機和選圖都可獨立於板子使用。

四個模型使用 [團隊 manifest](../../Yeah/models/checkpoint_manifest.json) 指定的資產。模型可放在 `Yuan/booth-demo/.local-models/`，或用 `--models-root` 指向另一個含有 `models/` 的目錄。沿用研究目錄的模型時，可直接指定 `--models-root` 為該目錄。FaceNet 的 VGGFace2 權重放在 `models/facenet/`，AdaFace 和 MagFace 的作者程式放在 `models/third_party/`，MobileFaceNet 的兩個 ONNX 檔放在 `models/insightface/buffalo_sc/`。獨立模型目錄也需要團隊的 `models/checkpoint_manifest.json`。權重與對應作者程式會核對雜湊，安裝的模型資產留在本機。

## 現場影像壓力測試

1. 拍攝或選入同一個人的參考照 A 和比對照 B。在相機導引框中拍完 A，取景會移到 B，拍完 B 會關閉相機串流。
2. 第二張照片就緒後自動驗證原照。可以用同一組照片分別按「JPEG Q75」及「高斯模糊 σ=1」重跑。B′ 會和 A、B 並排，電腦端與有連線的 ESP32-S3 都使用同一張 A 和畫面上的 B′。
3. 每個模型節點保留原照分數與判定。B 和 B′ 的 SSIM、LPIPS AlexNet、DISTS 獨立量測。第一次進場請先跑一輪，確認 AlexNet 和 VGG16 權重可載入。資產或套件缺少時，個別指標會顯示「未量測」。

這兩個條件沿用 [Yeah V2 指標定義](../../Yeah/docs/METRICS.md) 裡的 OpenCV JPEG 品質 75 和 Gaussian 7×7、σ=1。高斯模糊結果以無損 PNG 傳送。展台固定 A 並只處理 B，方便現場觀察哪張照片變了。正式 [V2 穩健性批次](../../Yeah/results/transfer/lfw_dev_100_five_model_v2/analysis/REPORT.md) 對雙照同步施作，所以現場分數不能直接跟批次統計合併。

## Windows 交接

Windows 用同一套 `server.py` 和 `web/`。先用 `-Mode Local` 確認相機、選圖、兩個處理條件與軟體分數，再用 `-Mode Live` 加入 ESP32-S3。使用已有 PyTorch、facenet-pytorch、insightface、onnxruntime、OpenCV、NumPy、Pillow、pyserial、scikit-image、LPIPS 和 DISTS-pytorch 的研究環境。

```powershell
.\Start-Booth.cmd -Mode Local -Python "C:\research-venv\Scripts\python.exe" -ResearchRoot "C:\project\Yeah"
.\Start-Booth.cmd -Mode Live -Python "C:\research-venv\Scripts\python.exe" -ResearchRoot "C:\project\Yeah" -SerialPort COM4
```

使用已燒錄 V2 展示韌體的 ESP32-S3 N16R8。可用 `-Detector "C:\assets\det_500m.onnx"` 指定板端偵測器，或在網頁「設備設定」選 COM 埠。闔上正在使用該埠的終端或監看程式。板端前處理和 USB 通訊沿用 [V2 實板專案](../esp32s3-v2-dev100/)，硬體缺席或中途斷線時，電腦端仍可出分。

交接驗收包括現場相機拍兩張、JPEG 與高斯模糊各跑一次、確認 Windows 能載入四個模型、USB 拔除後電腦端仍有結果，以及按「清除」可開始下一組。展台不把照片寫入檔案或上傳。板上 `CLEAR` 停用前輪參考特徵，RAM 位元組在下次註冊覆蓋或斷電時清除。

## 更新歷史實測紀錄

頁底的 Development 100 折疊區使用獨立的正式批次彙總。若有團隊驗收的新數據，在 repo 根目錄執行下列命令，重啟服務載入新彙總。

```powershell
py -3.13 Yuan/booth-demo/refresh_evidence.py --board-summary "C:\results\model_comparison.csv"
```
