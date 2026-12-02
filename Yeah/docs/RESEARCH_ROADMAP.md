# CoST-Face 研究路線圖

**最後更新｜2026-12-02**

本文件是 Yeah 後續研究方向、里程碑與驗收標準的長期入口。正式研究狀態、可引用數字與 artifact provenance 以 [RESEARCH_STATUS.md](RESEARCH_STATUS.md) 為準，重要決策沿革記於 [RESEARCH_LOG.md](RESEARCH_LOG.md)。

## 研究動機與核心問題

Development 100 的正式結果顯示，Landmark-SLIC Mask 在 PGD 與 MI-FGSM 下均改善 SSIM、LPIPS 與 DISTS，但在多數 victim／演算法組合中，加入遮罩後觀察到的 transfer ASR 較低。共同可評估樣本中，FaceNet 的 PGD 比較有小幅反向差異，估計仍有不確定性。現行遮罩平均允許修改 12.64% 的像素，兩種 masked 方法實際修改約 12.18–12.19%。這些是特定 Development cohort 的觀察，區域選擇、面積、最佳化與模型差異各自的影響仍待釐清。見 [正式驗證與補充分析](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md)。

暫定研究名稱為 **CoST-Face**，擬研究 **CoST（Consistency-guided Spatial Transfer Mask）**。保留 SLIC 超像素分割，探索如何定義不同影像變換之間的一致性、如何評估區域，以及如何以明確的數學規則在空間預算下產生每張影像的遮罩。核心問題是在固定空間修改面積與擾動預算、且感知品質相近的前提下，CoST 是否能相較於 Landmark-SLIC Mask 改善黑箱跨模型轉移與變換下的穩健性。任務沿用 LFW 同身份 A/B pair 的 untargeted verification dodging。

預期貢獻包括可重現的自適應遮罩規則、可獨立搭配 PGD 與 MI-FGSM 的遮罩模組，以及可量化轉移、感知品質與穩健性取捨的成對評估。原創性有待文獻比較，效果方向與幅度有待驗證。

- **跨身份與影像**：對每張輸入影像應用同一生成規則，分別產生符合該影像的遮罩。
- **跨模型**：候選遮罩的生成、選擇與推論皆排除目標模型梯度，對不同目標模型使用同一規格。固定版本後，同一對抗樣本供各 victim 評估。
- **跨演算法**：同一遮罩模組依一致的輸入與輸出契約接到 PGD、MI-FGSM，分別評估其效果。

## 已完成的 Baseline 與程式架構

| 已完成項目 | 對後續研究的用途 |
| --- | --- |
| 歷史 LFW 五人與 frozen 20 人實驗 | PGD、MI-FGSM、Landmark-SLIC 的對照與感知品質經驗。各版本沿用其原 cohort 與門檻。 |
| Frozen 20 四方法 v3 與兩人 momentum ablation | 提供遮罩與 momentum 可能交互作用的機制線索。兩個選定個案的觀察限於該對照。 |
| Development 100 五模型正式 benchmark | PGD、MI-FGSM、PGD+Mask、MI-FGSM+Mask 共 400 筆方法×身份紀錄，含 372 張 PNG 與 28 筆 ArcFace clean detection skip。ArcFace 為 surrogate，FaceNet、AdaFace、MobileFaceNet、MagFace 為 victims。另有五模型共同 clean-eligible 的 83 人成對分析。 |
| 正式成果驗證與補充分析 | 已有模型別 ASR、conditional ASR、cosine drop、感知品質、面積、遮罩外像素及成對比較。以 [正式報告及其附表](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md) 為對照。 |

現行 [Landmark-SLIC 模組](../advface/constraints/landmark_superpixel.py) 從 landmark 多邊形與 SLIC 分割產生原圖座標的二值遮罩，選取與多邊形相交的超像素。[Attack registry](../advface/attacks/registry.py) 負責將 constraint 接到 [PGD](../advface/attacks/pgd.py) 與 [MI-FGSM](../advface/attacks/mi_fgsm.py)，兩者亦可接收預先計算的遮罩。正式 [runner](../scripts/formal_five_model.py) 處理產物及 provenance，[多模型評估模組](../advface/evaluation/multi_victim.py) 負責 v2 門檻與彙總。未來沿用遮罩生成與演算法更新分離的架構，介面細節依設計審查決定。

## Development 基線複核

[2026-12-02 補充研究](../results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/REPORT.md) 驗證既有 PNG、固定門檻與評估，並實測影像處理。Red Test 確認零起點 self-cosine 的解析梯度為零，FP32 計算殘差可觸發首步。正式 Development 100 用於描述保存影像的效應。M2 生成可行性與 M3 方法比較仍需先驗證可重現的起點。Development 20 等面積隨機 SLIC 完成幾何控制，攻擊效果比較暫停。

[Baseline V2 規格與操作手冊](BASELINE_V2.md) 凍結新版 Development 100 比較協定。V1 保留為歷史證據。CoST 的生成與成對比較採正式驗收後的 V2；Development 20 控制組另行管理。

## 待研究問題

- 一致性應如何定義與度量？哪些可比較變換、對應座標與有效區域能支持可檢驗的定義？評估時如何區分設計中使用的變換與另外保留的測試條件？
- 區域評估應考慮哪些量？如何處理超像素大小不同、面積上限無法剛好配平、分數相同與失敗個案？完整規則應能用數學定義重現輸入、區域評分、約束、選擇與邊界情況。
- 一致性是否提供超出既有 landmark 選區與面積配平對照的資訊？效果是否依賴 PGD 或 MI-FGSM、個別 victim 或特定變換條件？
- 如何區分影像對的 cosine shift、跨門檻成功、偵測失敗與感知變化，並量化樣本不足及多重比較造成的不確定性？

## 里程碑與驗收標準

| 里程碑 | 進度 | 驗收標準 |
| --- | --- | --- |
| M0 基線與研究治理 | 完成 | 正式基線、程式入口、可引用成果、Development/OOS 邊界及維護責任均有文件入口。 |
| M1 文獻與評估規格 | 待研究 | 比較相關方法及可能的貢獻範圍；在 Development 評估前記錄候選規則、主要假設、對照、固定預算、品質容許差、主要效果指標、分母、穩健性條件與判讀標準。 |
| M2 工程可行性 | 待研究 | 候選遮罩有可重現的輸入、設定與 provenance；可獨立接入兩種演算法。驗證面積控制、遮罩外零修改、量化前預算及序列化容許差，並記錄失敗處理。 |
| M3 Development 成對評估 | 待研究 | 同身份、同演算法對照 Landmark-SLIC Mask，固定 A/B、模型與門檻，配平空間預算並固定擾動預算與攻擊設定。分開記錄允許修改面積與實際修改面積；依事前規則處理面積殘差及品質超出容許差的配對。報告 SSIM、LPIPS、DISTS、ASR／conditional ASR、cosine drop、分母與失敗類型，分開呈現 source 與各 victim。以身份為成對單位，報告效果量與區間，依預定規則處理多重比較、變換條件與消融。 |
| M4 凍結與獨立驗證 | 尚未啟用 | 先完成 Development 判讀並凍結方法、參數、程式版本、門檻、指標、排除規則及分析計畫。另行確認啟用後，才對 OOS 做獨立驗證並保留完整 provenance。 |

ASR 或穩健性提升的結論須有符合配對與品質條件的證據，並達到預先訂定的效果與不確定性標準。若效果不一致、精度不足或品質無法配平，記錄限制與適用範圍。現階段完成方向與維護規範，CoST 的設計、實作及效果驗證仍待研究。

## 資料隔離與維護規範

- Design、調參、候選篩選與除錯使用 Development。Frozen OOS 228 保留給方法凍結後的獨立驗證，啟用前禁止 OOS 模型評分、攻擊、門檻調整與方法選擇。沿用 [v2 split audit](../data/datasets/lfw/evaluation_splits/v2/audit.json) 與固定的 Calibration v2。
- 保存 Development 100 的正式 run、模型與設定識別、原始 PNG、JSON、摘要與校驗清單。後續研究使用獨立、具版本的設定及輸出路徑。對歷史成果的補充分析從既有資料讀取，另存可追溯輸出。備份與還原依 [正式成果操作手冊](FORMAL_BENCHMARK_OPERATIONS.md)。
- 完成重要研究、變更方向或形成新結論時，在同一變更同步更新本路線圖與 [研究狀態](RESEARCH_STATUS.md)，並在 [研究日誌](RESEARCH_LOG.md) 記錄日期、決策、證據與限制。路線圖更新進度與下一個驗收項目，研究狀態更新正式成果引用與 provenance。
