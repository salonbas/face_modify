# 人臉驗證實驗台

同一組照片由四個電腦端模型和一塊 ESP32-S3 分別作 1:1 比對。流程圖會依本機服務送出的事件更新，兩路分開回傳結果。軟體端依序執行 FaceNet、AdaFace、MagFace 和 MobileFaceNet，ESP32-S3 同時執行板上註冊與比對。

## 先跑假資料

從 repo 根目錄執行 `python3 -B Yuan/booth-demo/server.py`，或在 Windows 雙擊 `Start-Booth.cmd` 選 1。使用 Edge 或 Chrome 開啟 [本機展台](http://127.0.0.1:8765/)，按「執行測試樣本」。

[樣本設定](mock.json) 包含四個軟體分數與一個板上分數。MagFace 的 0.172 低於門檻，其他三個軟體模型和板上分數均通過。這組資料用來驗收動線、狀態和輸出。照片是用內建 ImageGen 生成的 [虛構人物雙照](web/sample-pair.jpg)，沒有用來計算這些假分數。圖片生成採一張左右各半的自然人像試拍照，同一虛構成年女性在左側正面、右側微轉和微笑。

## Windows 現場驗證

本目錄和 `../esp32s3-v2-dev100` 放在原 repo 的 `Yuan` 下。展台使用 Yuan 已驗證的板上協定與前處理，電腦模型則唯讀使用團隊的 `Yeah/advface`、V2 門檻、作者程式及模型資產。模型權重和韌體由既有研究環境提供。

1. 接上已燒錄 V2 實測韌體和 MobileFaceNet INT8 模型的 ESP32-S3 N16R8。關閉占用 COM 埠的終端或監看程式。
2. 使用已有 `torch`、`facenet-pytorch`、`insightface`、`onnxruntime`、OpenCV、NumPy、Pillow 和 `pyserial` 的研究 Python 環境。板子單獨使用的依賴見 [原實板 requirements](../esp32s3-v2-dev100/requirements.txt)。使用現成的研究環境可避免重新組合四個模型的依賴。
3. 將下方路徑換成 Windows 機器上的實際路徑，從 `Yuan/booth-demo` 執行。省略 `-ResearchRoot` 時預設使用 repo 的 `Yeah`；若有明確指定研究目錄，啟動器可從該處找板上前處理的偵測模型。

```powershell
.\Start-Booth.cmd -Mode Live -Python "C:\research-venv\Scripts\python.exe" -ResearchRoot "C:\project\Yeah"
```

如要明確指定偵測器或板子，使用 `-Detector "C:\assets\det_500m.onnx"` 或 `-SerialPort COM4`。頁面也可以用「設備設定」選 COM 埠和確認板子。可直接以既有 Python 執行 `server.py --detector <path> --research-root <path>`。

### 上攤驗收

- 按「現場拍攝」，以一名同意參與的人拍兩張，或選兩個 JPG／PNG。確認電腦四個結果逐一出分，板上顯示實測分數、門檻和計時。第一次載入電腦模型會花較久，開展前先跑一輪。
- 板子拔掉時，電腦端仍可驗證，板上單獨顯示未連線或回應失敗。個別軟體模型資產或套件缺失時，對應列會顯示未完成，終端會指出原因。
- 按「清除」換人。照片和分數在本機記憶體處理，沒有寫入檔案或上傳。既有板上 `CLEAR` 會停用前輪參考特徵，RAM 位元組在下次註冊覆蓋，或隨斷電清除。

## 更新已有實驗結果

下方的 Development 100 折疊區獨立於現場出分，使用正式批次彙總。PGD、MI-FGSM 有六端共同身份資料，兩個 Mask 方法目前只有五軟體共同身份。若已有團隊驗收的新彙總，從 repo 根目錄重新產生 `evidence.json`。

```powershell
py -3.13 Yuan/booth-demo/refresh_evidence.py --board-summary "C:\results\model_comparison.csv"
```

每種有板上結果的方法需提供同一共同身份集合的六列，沿用 [V2 實板彙總 CSV](../esp32s3-v2-dev100/data/model_comparison.csv) 的 `method,model,cohort,cohort_n,success_n` 與 `six_model_common` 口徑。重新啟動本機服務即可載入新彙總。
