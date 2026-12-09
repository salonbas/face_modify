---
name: evaluation
description: Analyze or review Yeah LFW verification metrics, paired effects, robustness, perceptual quality, and C1/C2 controls using stored research evidence.
---

- 讀 [指標定義](../../../docs/METRICS.md)，再依 [研究狀態](../../../docs/RESEARCH_STATUS.md) 選正確版本的逐筆資料及摘要。由逐筆分數核對分母與 crossing，保留偵測失敗、clean rejection 與缺值。
- 比較前固定同身份、各比較臂都具有效分數的 cohort。分開報 surrogate 與各 victim，以及 Original 與各變換的 clean TAR。結果列分子、分母、效果量及區間，並標明探索性多重比較。
- 讀 [協定中的控制組](../../../docs/BASELINE_V2.md#等面積控制組) 再判讀 C1/C2。區分全圖面積、有效取樣面積與實際像素修改。以身份為推論單位，控制組的重複遮罩先在身份內彙總。
