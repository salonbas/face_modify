# Development 100 Baseline V2

2026-12-02 [Red Test](../results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/REPORT.md) 指出，零擾動起點的 self-cosine 解析梯度為零，V1 第一個更新可由 FP32 殘差觸發。V1 保留為歷史 PNG 實證，CoST 後續方法比較採 V2 規格。正式 V2 已完成運算與本機驗收。

## 研究契約

| 項目 | Baseline V1 | Baseline V2 |
| --- | --- | --- |
| 起點 | 零擾動 | 在原圖 RGB 像素域均勻抽取 ±0.255 通道值，取主 seed 與身份字串 SHA-256 前八 bytes 的低 63 位作為種子。四方法使用同一抽樣，遮罩方法僅保留允許區域內的起點。 |
| 可微分對齊 | 邊界像素延伸 | ArcFace 的 B 影像五點對齊矩陣固定。雙線性補零與 OpenCV 邊界規格一致，兩套插值有數值差異。 |
| PNG 序列化 | 浮點截尾，歷史最大通道差 11 | 最近整數（ties-to-even），浮點預算 0.04，序列化最大 10/255。遮罩外須逐像素等於解碼 B。 |
| 失敗與分母 | 歷史報告保留原始欄位與分母 | A、B、B_adv 偵測失敗分開記錄。無效 embedding 或非預期運算錯誤中止。 |
| 產物 | V1 歷史輸出 | 獨立設定、run contract、模型與執行時資產雜湊、每張 PNG provenance、分階段 checksum。 |

A 與 B 為同身份不同照片。PGD 和 MI-FGSM 降低固定可微分 ArcFace 對 B 與擾動 B 的 self-cosine。原圖域浮點 L∞=0.04、200 步、α=0.0002、MI-FGSM μ=1、TV=0。Landmark-SLIC 固定於乾淨 B，同一遮罩供兩種 masked 方法。遮罩選區、模型權重、Development 100 篩選與 Calibration v2 FAR 1% 操作點沿用既有設定。OOS 只核對隔離清單，檔案校驗限 Development 100 的 200 張照片。

Frozen [V2 config](../configs/lfw_dev_100_baseline_v2.json) 定義執行設定與門檻來源，[指標規格](METRICS.md) 定義分母、穩健性條件及統計口徑。V1/V2 差異包含起點、對齊與量化的合併效應。

## 等面積控制組

既有 C1 為 Dev20 × 3，由種子控制超像素遍歷順序，再以 subset sum 對齊全圖像素數，抽樣機率受排序影響。C1 精確配平全圖面積，平均只有 29.3% 允許區落在 ArcFace 對齊取樣支撐內，Landmark-SLIC 為 97.2%。

C2 定義 ArcFace 支撐為對齊至 112×112、使用雙線性補零時，對任一輸出像素有正插值權重的原圖像素集合。有效面積為遮罩與該集合交集的像素數。另報 68 點凸包重疊、全圖面積、分散度及連通元件。C2 只抽取至少一半面積落於支撐內的完整超像素，固定 hash seed 的順序搭配加權 subset sum，每身份五個不同遮罩。100 個 C2 mask 的有效面積皆精確配平。總面積與臉部凸包重疊仍有差異。幾何證據與完整標籤在 [控制組稽核](../results/control_spec_v2/control_spec_audit.json)。

控制組獨立保留。後續效果分析以身份為單位，先對每人的 K 次結果取平均，再和同身份 Landmark 結果配對。以身份重抽樣 20,000 次，報 paired mean、百分位 95% CI、雙尾 Wilcoxon（SciPy 依 ties/zeros 選擇方法）及身份內 pooled SD／ICC(1)。先凍結各指標的缺值處理、主要比較與多重比較方案，再啟用控制組運算。

## 正式驗收與交付

2026-12-09 正式驗收通過。原始程式版本為 `cd3475c698d0bf34bef9c7211336d5daa5a71000`，詳見 [run.json](../results/transfer/lfw_dev_100_five_model_v2/formal/run.json) 及逐張 provenance。[正式報告](../results/transfer/lfw_dev_100_five_model_v2/analysis/REPORT.md) 提供結果、配對比較與限制；[重現與驗證](REPRODUCIBILITY.md) 提供 Git 交付、校驗與本機驗證入口。
