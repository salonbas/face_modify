# Development 100 Baseline V2

2026-12-02 Red Test 指出，零擾動起點的 self-cosine 解析梯度為零，V1 第一個更新可由 FP32 殘差觸發。V1 保留為歷史 PNG 實證，CoST 後續方法比較採 V2 規格。正式 V2 已完成運算與本機驗收。

## 研究契約

| 項目 | Baseline V1 | Baseline V2 |
| --- | --- | --- |
| 起點 | 零擾動 | 在原圖 RGB 像素域均勻抽取 ±0.255 通道值，取主 seed 與身份字串 SHA-256 前八 bytes 的低 63 位作為種子。四方法使用同一抽樣，遮罩方法僅保留允許區域內的起點。 |
| 可微分對齊 | 邊界像素延伸 | ArcFace 的 B 影像五點對齊矩陣固定。雙線性補零與 OpenCV 邊界規格一致，兩套插值有數值差異。 |
| PNG 序列化 | 浮點截尾，歷史最大通道差 11 | 最近整數（ties-to-even），浮點預算 0.04，序列化最大 10/255。遮罩外須逐像素等於解碼 B。 |
| 失敗與分母 | 歷史報告保留原始欄位與分母 | A、B、B_adv 偵測失敗分開記錄。無效 embedding 或非預期運算錯誤中止。 |
| 產物 | V1 歷史輸出 | 獨立設定、run contract、模型與執行時資產雜湊、每張 PNG provenance、分階段 checksum。 |

A 與 B 為同身份不同照片。PGD 和 MI-FGSM 降低固定可微分 ArcFace 對 B 與擾動 B 的 self-cosine。原圖域浮點 L∞=0.04、200 步、α=0.0002、MI-FGSM μ=1、TV=0。Landmark-SLIC 固定於乾淨 B，同一遮罩供兩種 masked 方法。遮罩選區、模型權重、Development 100 篩選與 Calibration v2 FAR 1% 操作點沿用既有設定。OOS 只核對隔離清單，檔案校驗限 Development 100 的 200 張照片。

最終評估以五模型各自的前處理與對齊流程比較 A/B_adv。成功需 A/B 通過同模型門檻且 A/B_adv 跌破門檻。ArcFace clean A 或 B 偵測失敗時，該身份四方法均保留 skip。ASR 分母是有 clean 及 adv cosine 的已生成樣本。Conditional ASR 再限於 clean 通過門檻者。共同分析限五模型 clean 均通過、四方法皆有完整分數的身份。各模型前處理見 [Calibration 規格](CALIBRATION_AND_THRESHOLDS.md)。MobileFaceNet 與 MagFace 的 held-out FAR 高於名義操作點。V1/V2 逐模型、逐方法在共同合格且具雙版本分數的身份比較，差異包含起點、對齊與量化一起改變的效應。

Original、JPEG Q75、Resize 50%（area 降採樣、linear 回原尺寸）和 7×7 Gaussian σ=1 同步作用於 A、B、B_adv，沿用固定門檻，另報 clean TAR 退化。SSIM 使用 RGB 通道與固定資料範圍，LPIPS 使用 AlexNet 及 [-1,1]，DISTS 使用 VGG 特徵及 [0,1]。影像變換後品質比較 T(B) 與 T(B_adv)，另列 B 與 T(B) 的品質差異。報表並列全圖允許修改比例、Landmark-SLIC 比例、實際修改比例與最大通道差。成對 ASR 報 McNemar exact p 值及身份 bootstrap 95% CI，穩健性差值與 Original 使用共同合格同身份。各模型、方法及條件的多重比較屬探索性。

## 等面積控制組

既有 C1 為 Dev20 × 3，由種子控制超像素遍歷順序，再以 subset sum 對齊全圖像素數，抽樣機率受排序影響。C1 精確配平全圖面積，平均只有 29.3% 允許區落在 ArcFace 對齊取樣支撐內，Landmark-SLIC 為 97.2%。

C2 定義 ArcFace 支撐為對齊至 112×112、使用雙線性補零時，對任一輸出像素有正插值權重的原圖像素集合。有效面積為遮罩與該集合交集的像素數。另報 68 點凸包重疊、全圖面積、分散度及連通元件。C2 只抽取至少一半面積落於支撐內的完整超像素，固定 hash seed 的順序搭配加權 subset sum，每身份五個不同遮罩。100 個 C2 mask 的有效面積皆精確配平。總面積與臉部凸包重疊仍有差異。幾何證據與完整標籤在 [控制組稽核](../results/control_spec_v2/control_spec_audit.json)。

控制組獨立保留。後續效果分析以身份為單位，先對每人的 K 次結果取平均，再和同身份 Landmark 結果配對。以身份重抽樣 20,000 次，報 paired mean、百分位 95% CI、雙尾 Wilcoxon（SciPy 依 ties/zeros 選擇方法）及身份內 pooled SD／ICC(1)。先凍結各指標的缺值處理、主要比較與多重比較方案，再啟用控制組運算。

## 離線執行

在 Mac 插電並開啟 Terminal。正式 CLI 使用既有 venv 和本地資料，需 4 GiB 可用記憶體及 2 GiB 可用磁碟。用 macOS sandbox 同時阻擋本機程序的網路存取。程式會啟用 caffeinate 抑制閒置休眠。

```sh
cd /Users/yeyilun/Documents/projects/face_modify_yeah/Yeah && /usr/bin/sandbox-exec -p '(version 1) (allow default) (deny network*)' .venv/bin/python scripts/run_baseline_v2_pipeline.py --execute
```

中斷後執行同一條命令，沿用同一 Git 版本、已核對的 PNG/metadata 及評估 checkpoint。若中斷發生在 PNG 寫入與 metadata 提交之間，CLI 會移入 V2 的 `orphaned/` 並重新執行該筆。內容或 provenance 不一致會中止。原始階段封存至 `analysis/formal_sha256.txt`，後續穩健性和報表另存。完成後可用同一 CLI 的 `--verify` 驗證。

正式輸出根目錄為 `results/transfer/lfw_dev_100_five_model_v2/`。報告為 `analysis/REPORT.md`，逐身份分數、成對分析、資源用量及 checksum 同在 `analysis/`。進度及攻擊階段 ETA 見 `pipeline.log`。

## 運算前工程驗收

- V1 舊清單 1,150 個檔案通過 SHA-256，含 372 張 PNG 與 400 筆正式紀錄。
- Development 100 的 B 影像中有 98 張可偵測並核對補零對齊。Torch/OpenCV 最大平均誤差 0.277 個像素值，最大單通道差 2.83。兩張 B 保留偵測失敗。Phil Gramm 的補零與邊界延伸平均誤差分別為 0.254、0.281。
- 前八位 Development 身份與 Phil Gramm 的遮罩內起始梯度 L2 約為零起點 FP32 殘差的 2.1 萬至 69.7 萬倍。相同裁切下 Torch 與 ONNX embedding cosine 最低為 0.99999988。選擇起點、對齊及量化規格使用數值及影像契約。
- 全測試套件 91 通過、1 個歷史 smoke 測試因缺本機 fixture 跳過。V2 定向重測 16 通過，含 FP64 駐點、seed、預算與量化、OpenCV 補零、零 momentum 等價及 ε=0 負控制。
- 兩人八張的產圖 wall time 為 646 秒。以同級 CPU 與既有 372 張的規模估算，預留約 9–12 小時和 2 GiB 可用空間。正式成果約數十至百餘 MiB。估算受 CPU 負載、失敗率及重用階段影響。
- macOS 網路封鎖下完成兩位身份、四方法、八張 PNG、五模型與四條件的 160 筆評分。最終 CLI 重用了已核對的 PNG 與可用的評分 checkpoint，產出 72 個 checksum 項目、20 筆方法配對及 20 筆 V1/V2 配對。最大通道差為 10，遮罩外零修改。DISTS 四條件抽驗與原套件一致，identity 對照的 SSIM/LPIPS/DISTS 分別為 1/0/0。完成後續跑保留原 checksum，竄改報告副本及指定 V1 輸出路徑均被拒絕。
- 工程判定 **READY**。正式 Development 100 由操作者啟動。驗收報告在本機 `results/smoke/baseline_v2_final_acceptance/analysis/REPORT.md`。

## 正式驗收與交付

2026-12-09 **本機正式驗收通過**。原始執行版本為 `cd3475c698d0bf34bef9c7211336d5daa5a71000`，以 [run.json](../results/transfer/lfw_dev_100_five_model_v2/formal/run.json) 及逐張 provenance 為準。正式 verifier 校驗三份清單，並用 Development 原圖解碼檢查全部正式 PNG。最終清單涵蓋 1,283 個檔案，內含 372 張生成圖、93 張正式遮罩、372 份逐張 metadata、400 份逐筆評估（含 28 skip）及 24 份逐筆穩健性與品質紀錄。另附原始 preflight 與最終清單本身。回歸結果為 91 通過，1 項歷史 smoke 缺 fixture 跳過。

正式記錄確認 Development 200 張來源照片通過 checksum，Development 100、OOS 228 及校正配對互相隔離。OOS 只核對清單；五模型、對齊與感知元件雜湊及 Calibration v2 操作點與 run provenance 一致。序列化最大差為 10/255，186 張 masked PNG 的遮罩外修改總數為零。浮點最大紀錄為 0.040000003，落在 verifier 的 1e-6 容差內。Original、JPEG、Resize、Blur 的逐筆評估共 8,000 列，與 80 個模型 × 方法 × 條件摘要的分母與成功數一致。DISTS 的原圖自比可出現四捨五入後的 −0.0000，與數值精度相符。

### 結果解讀

- 共同可評估的 83 人中，無遮罩 MI-FGSM 相對 PGD 在四個黑箱模型增加 8.4–14.5 個百分點。遮罩降低兩種演算法在五模型的共同 ASR，同時將平均修改面積從約 30.2–30.3% 降到 12.18–12.19%，並提升三項感知品質指標。PGD+Mask 的 SSIM／LPIPS／DISTS 為 0.9860／0.0143／0.0190。
- V1/V2 採固定門檻與逐模型同身份共同合格配對。ArcFace PGD 皆為 93/93。較大的變化包括 AdaFace MI-FGSM −12.8 點（95% CI −23.3 至 −2.3）、FaceNet MI-FGSM+Mask −10.1 點（−19.1 至 −1.1），以及 MagFace MI-FGSM +5.4 點（−4.3 至 +15.1）。V2 的 PNG 最大差從歷史 11/255 降到 10/255，四法平均修改面積與感知品質均接近 V1。同時改動起點、補值與量化，個別因素的貢獻仍待驗證。
- Resize 與 Gaussian Blur 在 V2 四個黑箱模型的 16 個方法格均降低共同合格配對成功率，與 V1 補充結果的方向一致。JPEG 對部分模型與方法的估計接近零，FaceNet 無遮罩 MI-FGSM 的估計提升 2.3 點，95% CI 跨零。估計比較限各條件與 Original 共同合格的個體，clean TAR 以 100 人另列。
- 成對 ASR 差以百分點呈現，方法與版本比較使用 20,000 次身份 bootstrap，影像條件配對使用 10,000 次。精確 McNemar p 值與 cosine-drop 的成對平均差及 95% CI 見 CSV。這些是 Development 探索性比較，p 值未做多重比較校正。C2 尚待效果實驗，區域選擇的因果效果及 OOS 外推仍無獨立證據。MobileFaceNet 與 MagFace 的 held-out FAR 高於名義 1%。

[正式報告](../results/transfer/lfw_dev_100_five_model_v2/analysis/REPORT.md)含四法五模型完整表格。[方法配對](../results/transfer/lfw_dev_100_five_model_v2/analysis/paired_comparisons.csv)、[版本配對](../results/transfer/lfw_dev_100_five_model_v2/analysis/v1_vs_v2_comparison.csv)與[穩健性](../results/transfer/lfw_dev_100_five_model_v2/analysis/robustness_summary.csv)提供分母、效果量與區間。[版本差異圖](baseline_v2_paired_asr.png)顯示 20 組配對與 95% 區間。後續研究在固定 Development、五模型與現行門檻下使用 V2，V1 供歷史比較。

### 組員取得與校驗

依專案交付指示，V2 沿用 V1 的普通 Git 方式，完整封存包含生成圖與正式遮罩。來源紀錄見 V1 交付稽核。[V1 交付稽核](V1_ARTIFACT_HANDOFF.md#影像共享-blocker-與保存流程)。

組員可從 GitHub main 取得完整封存包。在 repo 根目錄執行下列指令更新並校驗原始 bytes。正式結果可直接讀取。另行執行正式 verifier 時依[重現規格](REPRODUCIBILITY.md)準備本地資產。

```sh
git pull --ff-only origin main
cd Yeah/results/transfer/lfw_dev_100_five_model_v2
shasum -a 256 -c analysis/manifest_sha256.txt
```
