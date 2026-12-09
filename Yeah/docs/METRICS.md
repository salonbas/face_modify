# Development 100 Baseline V2 指標

## 驗證分數與分母

同身份參考 A、乾淨 probe B 與序列化 probe B_adv 進入每個模型各自的前處理。Cosine 為 `s(X,Y) = e(X)·e(Y) / (‖e(X)‖₂ ‖e(Y)‖₂)`，cosine drop 為 `s(A,B) − s(A,B_adv)`。該模型的門檻 τ 取自 [V2 config](../configs/lfw_dev_100_baseline_v2.json) 指定的 Calibration v2 欄位 `far_1e-2`。成功須同時滿足 `s(A,B) ≥ τ` 與 `s(A,B_adv) < τ`。

| 指標 | 分母 |
| --- | --- |
| ASR | 該方法已生成且該模型有有效 clean、adv 分數的身份 |
| Conditional ASR | 上述身份中 clean 通過同模型門檻者 |
| 五模型四方法共同 ASR | 五模型 clean 皆通過，且四方法五模型皆有完整 adv 分數的同批身份 |
| Clean TAR | 原 cohort 全部身份，分子為有效 clean 分數且通過門檻者 |

A、B、B_adv 偵測失敗分開記錄。ArcFace clean A/B 偵測失敗時，四方法都記 skip。空分母保留缺值。使用正式報表的 `joint_asr` 做四方法比較；共用 [多模型彙總](../advface/evaluation/multi_victim.py) 的 `paired_asr` 只要求五模型 clean 皆通過與該模型有 adv 分數，`joint_evaluable_asr` 另要求同一方法的五模型 adv 分數齊全。

## 校準

FAR 是有效 impostor pairs 的錯誤接受率，TAR 是有效 genuine pairs 的接受率。[校準實作](../advface/calibration.py) 以有效 train impostor 分數降序排列，取零基索引 `floor(目標 FAR × N)` 的分數，再用 `nextafter(score,+∞)` 取得門檻。Held-out pairs 用於估計既定門檻的表現。參考 [校準產物](../results/calibration/) 與 [split audit](../data/datasets/lfw/evaluation_splits/v2/audit.json)。MobileFaceNet 和 MagFace 的 held-out FAR 高於名義操作點。

## 像素、感知與穩健性

以解碼 B 與解碼 B_adv 計算全圖像素最大通道差、實際有任一通道變化的像素比例，以及允許修改的遮罩比例。浮點 L∞ 預算與 uint8 序列化後最大差各自報告。

- SSIM 使用原解析度 RGB，`channel_axis=2`，資料範圍 1。
- LPIPS AlexNet 與 DISTS VGG16 使用 RGB 等比例雙線性縮至長邊最多 256，輸入範圍分別為 [-1,1] 與 [0,1]。品質先逐身份計算，再取算術平均。
- Original、JPEG Q75、Resize 50%（area 降採樣、linear 回原尺寸）、7×7 Gaussian σ=1 對 A、B、B_adv 同步施作，沿用同一門檻。品質比較 T(B) 與 T(B_adv)，另報 B 與 T(B) 的差異。

## 成對分析

方法差以五模型四方法共同身份比較。V1/V2 依模型與方法取雙版本共同合格且分數齊全的同身份。穩健性差值以同模型同方法在 Original 和變換條件均 clean 合格且有效評分的身份計算，另報全 cohort 的 clean TAR。ASR 差以百分點呈現。方法與版本配對用雙尾 McNemar exact、身份 bootstrap 百分位 95% CI，亦報 cosine-drop 差與區間。穩健性差值使用身份 bootstrap。重抽樣次數及 seed 以 [V2 config](../configs/lfw_dev_100_baseline_v2.json) 為準。多重比較屬探索性，正式結果保留未校正的 p 值。
