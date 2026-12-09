# 研究日誌

- 2026-09 至 10 月｜固定五人和 Dev20 建立 PGD、MI-FGSM、Landmark-SLIC 與感知評估的對照。Dev20 的兩個選定案例中，降低 momentum 恢復 ArcFace crossing；機制線索限於該兩例。原始流程見 Git 歷史，教授報告保留於[研究狀態](RESEARCH_STATUS.md)。
- 2026-10-28 至 29｜確認零 momentum 的規格等價、發現舊 cohort 與 calibration 身份重疊，改凍結 Development 100、OOS 228 與身份隔離的 Calibration v2。CPU 計時及資產檢查曾使正式運算暫停，後續備齊五模型及所需 checkpoint。[分割稽核](../data/datasets/lfw/evaluation_splits/v2/audit.json)
- 2026-11-13 至 14｜完成 Development 100 五模型四方法 V1，保存正式 PNG、逐筆結果、成對分析與原始 provenance。[V1 正式分析](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md)
- 2026-12-02｜Red Test 確認零起點 self-cosine 的駐點與首步 FP32 殘差。利用已存 PNG 檢查變換敏感度。C1 全圖配平仍留下有效面積差，C2 配平 ArcFace 對齊的有效面積。控制組效果待研究。[補充研究](../results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/REPORT.md)、[控制證據](../results/control_spec_v2/control_spec_audit.json)
- 2026-12-09｜以確定性非零起點、補零對齊與最近整數量化的 V2 通過正式驗收，採為現行 Development 基準。V1 留作版本比較。[V2 協定與正式交付](BASELINE_V2.md#正式驗收與交付)
- 2026-12-10｜退休五人與 Dev20 執行流程，正式 V1/V2、分割、門檻與控制證據保留。CoST-Face 納入候選方向，下一步依文獻與 Development 結果判斷。[路線圖](RESEARCH_ROADMAP.md)
