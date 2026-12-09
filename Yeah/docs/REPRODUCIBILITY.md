# 正式成果重現與驗證

## 取得與唯讀校驗

具有 repo 讀取權限的組員可 clone 或更新 GitHub main。兩版 PNG、評估和 provenance 均由普通 Git 交付，V2 另包含正式遮罩。從 `Yeah/` 執行：

```sh
(cd results/transfer/lfw_dev_100_five_model_v1 && shasum -a 256 -c analysis_2026_11_14/formal_sha256.txt)
(cd results/transfer/lfw_dev_100_five_model_v2 && shasum -a 256 -c analysis/manifest_sha256.txt)
```

V1 與 V2 分別應通過 1,150 與 1,283 筆。這兩個檢查只需 Git 交付檔案。V2 verifier 另需 checksum 相符的 Development 原圖，以解碼檢查所有正式 PNG 的像素預算、遮罩外不變與逐張 provenance。

```sh
.venv/bin/python scripts/run_baseline_v2_pipeline.py --verify
.venv/bin/python -m pytest -q
```

## 環境與資產

從 `Yeah/` 建立 Python 3.12 環境。按照資料與模型各自的上游使用條款準備本機資產，存放路徑與作者下載連結見 [checkpoint manifest](../models/checkpoint_manifest.json)。AdaFace 和 MagFace 作者權重需手動下載至 manifest 指定位置。這兩份 SHA-256 識別專案凍結的權重副本。

```sh
python3.12 -m venv .venv
bash scripts/install_research_dependencies.sh
bash scripts/setup_five_model_sources.sh
.venv/bin/python scripts/setup_research_assets.py --accept-upstream-research-terms
.venv/bin/python scripts/setup_research_assets.py --verify-only
.venv/bin/python scripts/check_research_environment.py
```

資產安裝會從上游取得 LFW、InsightFace 與 FaceNet 資產，按 [LFW 影像清單](../data/datasets/lfw/images_sha256.txt) 及模型 manifest 檢查 bytes。模型推論與感知評估還需在 `.cache/torch/hub/checkpoints/` 準備 PyTorch 的 [AlexNet](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) 與 [VGG16](https://download.pytorch.org/models/vgg16-397923af.pth) 權重，完整雜湊見 [V2 preflight 實作](../advface/experiments/baseline_v2.py)。原始 LFW、第三方權重、快取與本機暫存保存在 Git 外。

## 獨立重現

正式執行的程式版本以 [V2 run.json](../results/transfer/lfw_dev_100_five_model_v2/formal/run.json) 為準，執行設定以 [config](../configs/lfw_dev_100_baseline_v2.json) 為準。需要重做已核准的實驗時，使用隔離 checkout 與獨立輸出路徑，先以 CLI `--preflight` 檢查資產、分割、校準、容量及執行條件。macOS 正式執行使用 `sandbox-exec` 阻擋網路；續跑須維持相同設定與 Git 版本。保存原始 run、逐張 provenance 與各階段 manifest。備份還原時依相對路徑放回已獲准使用的資產，先校驗原始 bytes。
