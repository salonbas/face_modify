# 研究狀態

## 現行 Development 100

**Baseline V2 已於 2026-12-09 驗收，為後續 Development 比較的正式基準。** 400 筆方法 × 身份紀錄含 372 張 PNG 與 28 筆 clean detection skip。方法共同分析涵蓋 83 位身份。Landmark-SLIC 改善感知品質並縮小修改面積，兩種演算法加遮罩後的五模型共同 ASR 皆下降。Resize 與 Gaussian Blur 降低四個 black-box 模型的配對成功率。結果限現行 Development 協定與指定變換。詳見 [V2 正式報告](../results/transfer/lfw_dev_100_five_model_v2/analysis/REPORT.md)、[成對比較](../results/transfer/lfw_dev_100_five_model_v2/analysis/paired_comparisons.csv)與[穩健性附表](../results/transfer/lfw_dev_100_five_model_v2/analysis/robustness_summary.csv)。

## 證據入口

| 研究用途 | 權威來源 |
| --- | --- |
| 現行協定、成果取得、統計 | [V2 協定](BASELINE_V2.md)、[重現與驗證](REPRODUCIBILITY.md)、[指標規格](METRICS.md) |
| V1 歷史基準與研究修正 | [V1 正式分析](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md)、[Red Test 與既有 PNG 穩健性](../results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/REPORT.md)、[V1/V2 配對](../results/transfer/lfw_dev_100_five_model_v2/analysis/v1_vs_v2_comparison.csv) |
| C1/C2 等面積控制 | [原始幾何證據](../results/control_spec_v2/control_spec_audit.json)。幾何配平已完成，效果仍待檢驗。 |
| 分割、模型與校準 | [split audit](../data/datasets/lfw/evaluation_splits/v2/audit.json)、[模型 manifest](../models/checkpoint_manifest.json)、[校準產物](../results/calibration/) |
| 教授 Meeting 正式報告 | [09-02](reports/meeting_2026_09_02/report.html)、[09-30](reports/meeting_2026_09_30/report.html)、[10-29](reports/meeting_2026_10_29/report.html)、[12-03](reports/meeting_2026_12_03/report.html) |

五人及 Dev20 研究已退休，歷史發現見[研究日誌](RESEARCH_LOG.md)。OOS 228 維持未啟用。CoST-Face 與其他候選方向由文獻和 Development 實證決定，見[研究路線圖](RESEARCH_ROADMAP.md)。
