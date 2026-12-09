# Research Log

- 2026-10-02 — 完成教授進度報告整理；目前剩餘核心問題為 Mask 對 MI-FGSM 的 white-box ASR 損失機制。
- 2026-10-02 — 建立 Mask × MI-FGSM gradient/trajectory diagnostic instrumentation；完整 frozen-20 diagnostic 待在可完成 200-step run 的環境執行。
- 2026-10-07 — 整理 Git reproducibility：納入 frozen split、calibration metadata 與正式研究產物，僅保留環境／快取／大型 raw assets 在 Git 外。
- 2026-10-07 — 將可重現實驗所需的 LFW / model assets 改為官方來源自動安裝至固定 repo-local 路徑；因上游 redistribution terms，不納入 Git LFS。
- 2026-10-28 — 完成 MI/PGD 更新式核對與 LFW split audit：μ=0 與 PGD+Mask 數學等價；現有 split 無可新增的未使用 development 身份，且 11 人與 calibration pair 定義重疊；本 checkout 缺 raw images／model weights，故未執行新 ablation。
- 2026-10-29 — 完成兩位 MI+Mask momentum 對照（μ=0/0.5 恢復 ArcFace 成功）、凍結 LFW v2 development 100/OOS 228 並建立身份隔離的 ArcFace/FaceNet calibration v2；舊 split、threshold 與正式 v3 結果未改。
- 2026-10-29 — 五模型 benchmark Stage 0 preflight：既有四方法攻擊時間外推 100 人需約 182 分鐘（僅 attack.apply），且三個新 checkpoint 尚未取得；依 60 分鐘上限觸發 Hard Stop，未執行新攻擊或 OOS 評估。
## 2026-10-29 — five-model readiness safety gate

Profiled one Development identity on CPU and rejected a zero-TV graph change
after paired timing comparison. Downloaded and hashed official/author-linked
AdaFace, MobileFaceNet, and MagFace checkpoints; implemented their inference
adapters and independent Calibration v2 thresholds. Development 100 clean
eligibility retained its full denominator (83 jointly eligible). Two-person
PGD+Mask end-to-end smoke and 66 tests passed. The fail-closed CLI refuses
formal execute because attack-only runtime exceeds 60 minutes and the safe
full executor is unfinished. Status: NOT READY; no 100-person attack started.

- 2026-10-29: Hardening audit: split isolation passed; Mac preflight crash fixed; atomic/checksummed artifact component and regression tests added. Formal five-model executor remains blocked pending WSL assets, integration, profile and end-to-end validation.


## 2026-11 至 2026-12

- 2026-11-13 至 2026-11-14 — 完成 Development 100 五模型四方法 benchmark，並驗證既有成果、補充像素與成對分析。[正式分析](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md)
- 2026-12-02 — 建立暫定 CoST-Face 研究主線與維護規範。CoST 實作及效果驗證待研究，OOS 保留未啟用。[研究路線圖](RESEARCH_ROADMAP.md)


## 2026-12-02 — Development 基礎與控制實驗複核

- 依[補充研究](../results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/REPORT.md)稽核既有 400 筆評估與 372 張 PNG，以單張首步梯度診斷確認零擾動 self-cosine 駐點。原始結果保留作固定影像實證，未重跑正式攻擊。
- 固定 JPEG Q75、半尺寸重取樣、Gaussian σ=1，使用既有 PNG 衡量轉移效應、共同樣本變化與正常同身份接受退化。
- 以 frozen Development 20 配對完成 seeded SLIC 全圖面積配平。因生成起點問題，暫停新控制攻擊與效果比較。OOS 維持未啟用。

## 2026-12-02 Baseline V2 工程接手

接續 Red Test，固定非零起點、雙線性補零與對稱量化。保留既定 A/B_adv 驗證、固定門檻與資料切分。以獨立目錄保存 V2，V1 仍保留原始產物與報告。[規格、驗收及夜間 CLI](BASELINE_V2.md)。

## 2026-12-09 — Development 100 Baseline V2 正式驗收

正式 verifier 通過，91 項測試通過、1 項歷史 smoke 因缺 fixture 跳過。四法各生成 93 張 PNG，四法共 28 筆 clean detection skip。共同分析含 83 個身份。遮罩外零修改，序列化最大差為 10/255。V2 成為後續 Development 比較基準，V1 保留供歷史比較。OOS 保持未啟用。[正式驗收與成果入口](BASELINE_V2.md#正式驗收與交付)。
