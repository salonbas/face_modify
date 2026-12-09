# Baseline V2 正式實驗與分析報告（lfw_dev_100_five_model_baseline_v2）

生成時間（Asia/Taipei）：2026-12-09T20:11:38.784052+08:00｜樣本數：100 identities｜共同 clean-eligible：83｜共同可評估：83。

## 1. 版本規格與 V1 → V2 變更摘要

- **保留架構**：同 LFW Development v2 分割、五模型、Calibration v2 (`far_1e-2`)、四方法（PGD、MI-FGSM、PGD+Mask、MI-FGSM+Mask）、Landmark-SLIC (`n_segments=100, compactness=10, sigma=0`)、`ε=0.04`、`steps=200`、`α=0.0002`、`μ=1.0`、`tv_weight=0.0`。
- **修正 1（非零確定性初始化）**：`random_start=True`, `init_eps=0.001` (`±0.255` px), `Uniform`, 依身份派生的 63-bit 確定性種子（跨方法同起點）。消除 V1 零起點 self-cosine 駐點與 FP32 捨入噪聲主導首步問題。
- **修正 2（對稱量化）**：`quantization=round`（`np.rint`），消除 V1 `astype(uint8)` 截尾不對稱性；序列化後實際 $L_\infty \le 10/255 = 0.039216 \le \varepsilon=0.04$，且零梯度背景像素於 $|\delta_0| < 0.5$ 下保持 0 改動。
- **修正 3（邊界補值一致）**：可微分對齊 `padding_mode=zeros`，對齊 OpenCV `norm_crop2` (`borderValue=0`)。
- **修正 4（結構化失敗紀錄）**：分開紀錄 `a_error`、`b_error`、`adv_error` 與 `error_stage`，避免將 clean 偵測失敗誤判為對抗圖偵測失敗。
- **歸因警告**：因 Baseline V2 同時修正初始化、量化方式與對齊補值，V1 與 V2 的差異為上述規格共同作用之結果，**不得全部歸因於初始化**。

## 2. ASR、Conditional ASR、共同可評估 ASR 與失敗拆解

成功為 clean A/B cosine ≥ 門檻且 A/B_adv cosine < 門檻。可評估 ASR 分母須有兩個 cosine；Conditional ASR 再要求 clean A/B 通過門檻。共同可評估要求全部五模型通過 clean 門檻，且四方法均有分數。偵測錯誤按 A、B、B_adv 分列，表中成對區間以身份重抽樣，p 值為未校正的探索性比較。

| 方法 | 模型 | 可評估 ASR | Conditional ASR | 共同可評估 ASR | Cosine (clean → adv, drop) | 失敗數 (A / B / Adv) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PGD | arcface | 93/93 (100.0%) | 93/93 (100.0%) | 83/83 (100.0%) | 0.687 → -0.268 (0.956) | 5 / 2 / 0 |
| PGD | facenet | 14/93 (15.1%) | 14/89 (15.7%) | 13/83 (15.7%) | 0.730 → 0.523 (0.208) | 0 / 0 / 0 |
| PGD | adaface | 37/92 (40.2%) | 37/86 (43.0%) | 35/83 (42.2%) | 0.636 → 0.155 (0.481) | 1 / 0 / 0 |
| PGD | mobilefacenet | 22/93 (23.7%) | 22/93 (23.7%) | 20/83 (24.1%) | 0.625 → 0.236 (0.389) | 5 / 2 / 0 |
| PGD | magface | 40/93 (43.0%) | 40/93 (43.0%) | 36/83 (43.4%) | 0.739 → 0.213 (0.526) | 5 / 2 / 0 |
| MI-FGSM | arcface | 92/93 (98.9%) | 92/93 (98.9%) | 82/83 (98.8%) | 0.687 → -0.044 (0.732) | 5 / 2 / 0 |
| MI-FGSM | facenet | 24/93 (25.8%) | 24/89 (27.0%) | 23/83 (27.7%) | 0.730 → 0.463 (0.267) | 0 / 0 / 0 |
| MI-FGSM | adaface | 45/92 (48.9%) | 45/86 (52.3%) | 43/83 (51.8%) | 0.636 → 0.131 (0.505) | 1 / 0 / 0 |
| MI-FGSM | mobilefacenet | 31/93 (33.3%) | 31/93 (33.3%) | 27/83 (32.5%) | 0.625 → 0.211 (0.414) | 5 / 2 / 0 |
| MI-FGSM | magface | 53/93 (57.0%) | 53/93 (57.0%) | 48/83 (57.8%) | 0.739 → 0.164 (0.574) | 5 / 2 / 0 |
| PGD+Mask | arcface | 79/93 (84.9%) | 79/93 (84.9%) | 72/83 (86.7%) | 0.687 → 0.020 (0.668) | 5 / 2 / 0 |
| PGD+Mask | facenet | 10/93 (10.8%) | 10/89 (11.2%) | 9/83 (10.8%) | 0.730 → 0.535 (0.195) | 0 / 0 / 0 |
| PGD+Mask | adaface | 17/92 (18.5%) | 17/86 (19.8%) | 17/83 (20.5%) | 0.636 → 0.248 (0.389) | 1 / 0 / 0 |
| PGD+Mask | mobilefacenet | 10/93 (10.8%) | 10/93 (10.8%) | 10/83 (12.0%) | 0.625 → 0.342 (0.283) | 5 / 2 / 0 |
| PGD+Mask | magface | 16/93 (17.2%) | 16/93 (17.2%) | 15/83 (18.1%) | 0.739 → 0.307 (0.432) | 5 / 2 / 0 |
| MI-FGSM+Mask | arcface | 35/93 (37.6%) | 35/93 (37.6%) | 31/83 (37.3%) | 0.687 → 0.166 (0.521) | 5 / 2 / 0 |
| MI-FGSM+Mask | facenet | 15/93 (16.1%) | 15/89 (16.9%) | 14/83 (16.9%) | 0.730 → 0.513 (0.217) | 0 / 0 / 0 |
| MI-FGSM+Mask | adaface | 13/92 (14.1%) | 13/86 (15.1%) | 13/83 (15.7%) | 0.636 → 0.269 (0.368) | 1 / 0 / 0 |
| MI-FGSM+Mask | mobilefacenet | 6/93 (6.5%) | 6/93 (6.5%) | 6/83 (7.2%) | 0.625 → 0.352 (0.273) | 5 / 2 / 0 |
| MI-FGSM+Mask | magface | 14/93 (15.1%) | 14/93 (15.1%) | 13/83 (15.7%) | 0.739 → 0.320 (0.419) | 5 / 2 / 0 |

## 3. 感知品質、像素預算與遮罩完整性

表內 Mask Coverage 和 Mask 外像素以同身份 Landmark-SLIC 區域計算。無遮罩方法允許修改全圖；兩種遮罩方法的遮罩外改動必須為零。

| 方法 | PNG 數 | Mask Coverage | 實際修改像素比例 | Mask 外修改像素 | 最大通道差 | Max Serialized L∞ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | 核心總秒數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PGD | 93 | 12.6% | 30.2% | 1049264 | 10/255 | 0.039216 | 0.9682 | 0.0415 | 0.0501 | 4088.3s |
| MI-FGSM | 93 | 12.6% | 30.3% | 1050060 | 10/255 | 0.039216 | 0.9373 | 0.0820 | 0.0676 | 3466.4s |
| PGD+Mask | 93 | 12.6% | 12.2% | 0 | 10/255 | 0.039216 | 0.9860 | 0.0143 | 0.0190 | 3598.9s |
| MI-FGSM+Mask | 93 | 12.6% | 12.2% | 0 | 10/255 | 0.039216 | 0.9776 | 0.0236 | 0.0249 | 4773.2s |

## 4. 共同可評估樣本成對方法比較

| 模型 | 比較 | n | 成功 (A vs B) | 差異 (pp) | 95% Bootstrap CI (pp) | Exact McNemar p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| arcface | MI-FGSM - PGD | 83 | 82 vs 83 | -1.2 | [-3.6, +0.0] | 1.00000 |
| arcface | PGD+Mask - PGD | 83 | 72 vs 83 | -13.3 | [-20.5, -6.0] | 0.00098 |
| arcface | MI-FGSM+Mask - MI-FGSM | 83 | 31 vs 82 | -61.4 | [-72.3, -50.6] | 0.00000 |
| arcface | MI-FGSM+Mask - PGD+Mask | 83 | 31 vs 72 | -49.4 | [-60.2, -38.6] | 0.00000 |
| facenet | MI-FGSM - PGD | 83 | 23 vs 13 | +12.0 | [+4.8, +20.5] | 0.00635 |
| facenet | PGD+Mask - PGD | 83 | 9 vs 13 | -4.8 | [-12.0, +1.2] | 0.28906 |
| facenet | MI-FGSM+Mask - MI-FGSM | 83 | 14 vs 23 | -10.8 | [-18.1, -4.8] | 0.00391 |
| facenet | MI-FGSM+Mask - PGD+Mask | 83 | 14 vs 9 | +6.0 | [-1.2, +14.5] | 0.22656 |
| adaface | MI-FGSM - PGD | 83 | 43 vs 35 | +9.6 | [+2.4, +18.1] | 0.03857 |
| adaface | PGD+Mask - PGD | 83 | 17 vs 35 | -21.7 | [-31.3, -12.0] | 0.00012 |
| adaface | MI-FGSM+Mask - MI-FGSM | 83 | 13 vs 43 | -36.1 | [-47.0, -26.5] | 0.00000 |
| adaface | MI-FGSM+Mask - PGD+Mask | 83 | 13 vs 17 | -4.8 | [-9.6, -1.2] | 0.12500 |
| mobilefacenet | MI-FGSM - PGD | 83 | 27 vs 20 | +8.4 | [+2.4, +14.5] | 0.01562 |
| mobilefacenet | PGD+Mask - PGD | 83 | 10 vs 20 | -12.0 | [-20.5, -4.8] | 0.00635 |
| mobilefacenet | MI-FGSM+Mask - MI-FGSM | 83 | 6 vs 27 | -25.3 | [-34.9, -15.7] | 0.00000 |
| mobilefacenet | MI-FGSM+Mask - PGD+Mask | 83 | 6 vs 10 | -4.8 | [-10.8, +0.0] | 0.21875 |
| magface | MI-FGSM - PGD | 83 | 48 vs 36 | +14.5 | [+6.0, +22.9] | 0.00183 |
| magface | PGD+Mask - PGD | 83 | 15 vs 36 | -25.3 | [-34.9, -15.7] | 0.00001 |
| magface | MI-FGSM+Mask - MI-FGSM | 83 | 13 vs 48 | -42.2 | [-53.0, -31.3] | 0.00000 |
| magface | MI-FGSM+Mask - PGD+Mask | 83 | 13 vs 15 | -2.4 | [-8.4, +3.6] | 0.68750 |

## 5. 影像處理穩健性（Original / JPEG Q75 / Resize 50% / Blur σ=1）

| 模型 | 方法 | 條件 | Conditional ASR | 差異 vs Original (pp, 95% CI) | Mean Cosine (clean → adv) |
| --- | --- | --- | ---: | ---: | ---: |
| arcface | PGD | original | 93/93 (100.0%) | — | 0.687 → -0.268 |
| arcface | MI-FGSM | original | 92/93 (98.9%) | — | 0.687 → -0.044 |
| arcface | PGD+Mask | original | 79/93 (84.9%) | — | 0.687 → 0.020 |
| arcface | MI-FGSM+Mask | original | 35/93 (37.6%) | — | 0.687 → 0.166 |
| arcface | PGD | jpeg75 | 92/92 (100.0%) | +0.0 [+0.0, +0.0] | 0.676 → -0.123 |
| arcface | MI-FGSM | jpeg75 | 88/92 (95.7%) | -3.3 [-7.6, +0.0] | 0.676 → -0.005 |
| arcface | PGD+Mask | jpeg75 | 56/92 (60.9%) | -23.9 [-32.6, -15.2] | 0.676 → 0.109 |
| arcface | MI-FGSM+Mask | jpeg75 | 26/92 (28.3%) | -9.8 [-17.4, -3.3] | 0.676 → 0.195 |
| arcface | PGD | resize50 | 78/93 (83.9%) | -16.1 [-23.7, -8.6] | 0.676 → 0.032 |
| arcface | MI-FGSM | resize50 | 74/93 (79.6%) | -19.4 [-28.0, -11.8] | 0.676 → 0.043 |
| arcface | PGD+Mask | resize50 | 23/93 (24.7%) | -60.2 [-69.9, -50.5] | 0.676 → 0.207 |
| arcface | MI-FGSM+Mask | resize50 | 17/93 (18.3%) | -19.4 [-28.0, -11.8] | 0.676 → 0.239 |
| arcface | PGD | blur1 | 81/93 (87.1%) | -12.9 [-20.4, -6.5] | 0.678 → 0.013 |
| arcface | MI-FGSM | blur1 | 77/93 (82.8%) | -16.1 [-23.7, -9.7] | 0.678 → 0.036 |
| arcface | PGD+Mask | blur1 | 26/93 (28.0%) | -57.0 [-66.7, -46.2] | 0.678 → 0.196 |
| arcface | MI-FGSM+Mask | blur1 | 19/93 (20.4%) | -17.2 [-25.8, -9.7] | 0.678 → 0.234 |
| facenet | PGD | original | 14/89 (15.7%) | — | 0.730 → 0.523 |
| facenet | MI-FGSM | original | 24/89 (27.0%) | — | 0.730 → 0.463 |
| facenet | PGD+Mask | original | 10/89 (11.2%) | — | 0.730 → 0.535 |
| facenet | MI-FGSM+Mask | original | 15/89 (16.9%) | — | 0.730 → 0.513 |
| facenet | PGD | jpeg75 | 7/87 (8.0%) | -6.9 [-13.8, -1.1] | 0.712 → 0.536 |
| facenet | MI-FGSM | jpeg75 | 25/87 (28.7%) | +2.3 [-3.4, +9.2] | 0.712 → 0.467 |
| facenet | PGD+Mask | jpeg75 | 11/87 (12.6%) | +1.1 [-2.3, +5.7] | 0.712 → 0.549 |
| facenet | MI-FGSM+Mask | jpeg75 | 12/87 (13.8%) | -2.3 [-5.7, +0.0] | 0.712 → 0.521 |
| facenet | PGD | resize50 | 3/88 (3.4%) | -10.5 [-18.6, -3.5] | 0.720 → 0.600 |
| facenet | MI-FGSM | resize50 | 14/88 (15.9%) | -9.3 [-16.3, -2.3] | 0.720 → 0.529 |
| facenet | PGD+Mask | resize50 | 4/88 (4.5%) | -7.0 [-12.8, -2.3] | 0.720 → 0.601 |
| facenet | MI-FGSM+Mask | resize50 | 8/88 (9.1%) | -5.8 [-11.6, -1.2] | 0.720 → 0.570 |
| facenet | PGD | blur1 | 5/86 (5.8%) | -8.1 [-15.1, -2.3] | 0.704 → 0.582 |
| facenet | MI-FGSM | blur1 | 10/86 (11.6%) | -14.0 [-20.9, -7.0] | 0.704 → 0.513 |
| facenet | PGD+Mask | blur1 | 4/86 (4.7%) | -7.0 [-12.8, -2.3] | 0.704 → 0.583 |
| facenet | MI-FGSM+Mask | blur1 | 7/86 (8.1%) | -7.0 [-12.8, -2.3] | 0.704 → 0.555 |
| adaface | PGD | original | 37/86 (43.0%) | — | 0.636 → 0.155 |
| adaface | MI-FGSM | original | 45/86 (52.3%) | — | 0.636 → 0.131 |
| adaface | PGD+Mask | original | 17/86 (19.8%) | — | 0.636 → 0.248 |
| adaface | MI-FGSM+Mask | original | 13/86 (15.1%) | — | 0.636 → 0.269 |
| adaface | PGD | jpeg75 | 28/87 (32.2%) | -11.6 [-18.6, -5.8] | 0.641 → 0.186 |
| adaface | MI-FGSM | jpeg75 | 43/87 (49.4%) | -3.5 [-8.1, +0.0] | 0.641 → 0.145 |
| adaface | PGD+Mask | jpeg75 | 12/87 (13.8%) | -7.0 [-12.8, -2.3] | 0.641 → 0.268 |
| adaface | MI-FGSM+Mask | jpeg75 | 13/87 (14.9%) | -1.2 [-3.5, +0.0] | 0.641 → 0.275 |
| adaface | PGD | resize50 | 11/88 (12.5%) | -31.8 [-42.4, -22.4] | 0.644 → 0.275 |
| adaface | MI-FGSM | resize50 | 30/88 (34.1%) | -18.8 [-27.1, -10.6] | 0.644 → 0.195 |
| adaface | PGD+Mask | resize50 | 5/88 (5.7%) | -14.1 [-22.4, -7.1] | 0.644 → 0.341 |
| adaface | MI-FGSM+Mask | resize50 | 12/88 (13.6%) | -2.4 [-5.9, +0.0] | 0.644 → 0.321 |
| adaface | PGD | blur1 | 13/88 (14.8%) | -29.8 [-39.3, -20.2] | 0.644 → 0.266 |
| adaface | MI-FGSM | blur1 | 31/88 (35.2%) | -19.0 [-27.4, -10.7] | 0.644 → 0.183 |
| adaface | PGD+Mask | blur1 | 6/88 (6.8%) | -13.1 [-20.2, -6.0] | 0.644 → 0.333 |
| adaface | MI-FGSM+Mask | blur1 | 12/88 (13.6%) | -2.4 [-6.0, +0.0] | 0.644 → 0.315 |
| mobilefacenet | PGD | original | 22/93 (23.7%) | — | 0.625 → 0.236 |
| mobilefacenet | MI-FGSM | original | 31/93 (33.3%) | — | 0.625 → 0.211 |
| mobilefacenet | PGD+Mask | original | 10/93 (10.8%) | — | 0.625 → 0.342 |
| mobilefacenet | MI-FGSM+Mask | original | 6/93 (6.5%) | — | 0.625 → 0.352 |
| mobilefacenet | PGD | jpeg75 | 13/93 (14.0%) | -9.7 [-16.1, -4.3] | 0.621 → 0.276 |
| mobilefacenet | MI-FGSM | jpeg75 | 27/93 (29.0%) | -4.3 [-9.7, +0.0] | 0.621 → 0.232 |
| mobilefacenet | PGD+Mask | jpeg75 | 6/93 (6.5%) | -4.3 [-8.6, -1.1] | 0.621 → 0.365 |
| mobilefacenet | MI-FGSM+Mask | jpeg75 | 6/93 (6.5%) | +0.0 [-3.2, +3.2] | 0.621 → 0.362 |
| mobilefacenet | PGD | resize50 | 5/93 (5.4%) | -18.3 [-26.9, -10.8] | 0.611 → 0.358 |
| mobilefacenet | MI-FGSM | resize50 | 13/93 (14.0%) | -19.4 [-28.0, -11.8] | 0.611 → 0.286 |
| mobilefacenet | PGD+Mask | resize50 | 2/93 (2.2%) | -8.6 [-15.1, -3.2] | 0.611 → 0.420 |
| mobilefacenet | MI-FGSM+Mask | resize50 | 4/93 (4.3%) | -2.2 [-5.4, +0.0] | 0.611 → 0.400 |
| mobilefacenet | PGD | blur1 | 5/93 (5.4%) | -18.3 [-26.9, -10.8] | 0.612 → 0.357 |
| mobilefacenet | MI-FGSM | blur1 | 12/93 (12.9%) | -20.4 [-29.0, -12.9] | 0.612 → 0.283 |
| mobilefacenet | PGD+Mask | blur1 | 2/93 (2.2%) | -8.6 [-15.1, -3.2] | 0.612 → 0.420 |
| mobilefacenet | MI-FGSM+Mask | blur1 | 4/93 (4.3%) | -2.2 [-5.4, +0.0] | 0.612 → 0.399 |
| magface | PGD | original | 40/93 (43.0%) | — | 0.739 → 0.213 |
| magface | MI-FGSM | original | 53/93 (57.0%) | — | 0.739 → 0.164 |
| magface | PGD+Mask | original | 16/93 (17.2%) | — | 0.739 → 0.307 |
| magface | MI-FGSM+Mask | original | 14/93 (15.1%) | — | 0.739 → 0.320 |
| magface | PGD | jpeg75 | 24/93 (25.8%) | -17.2 [-24.7, -9.7] | 0.734 → 0.252 |
| magface | MI-FGSM | jpeg75 | 48/93 (51.6%) | -5.4 [-10.8, +0.0] | 0.734 → 0.181 |
| magface | PGD+Mask | jpeg75 | 12/93 (12.9%) | -4.3 [-8.6, -1.1] | 0.734 → 0.331 |
| magface | MI-FGSM+Mask | jpeg75 | 14/93 (15.1%) | +0.0 [-3.2, +3.2] | 0.734 → 0.332 |
| magface | PGD | resize50 | 5/93 (5.4%) | -37.6 [-47.3, -28.0] | 0.724 → 0.392 |
| magface | MI-FGSM | resize50 | 28/93 (30.1%) | -26.9 [-35.5, -18.3] | 0.724 → 0.256 |
| magface | PGD+Mask | resize50 | 1/93 (1.1%) | -16.1 [-23.7, -9.7] | 0.724 → 0.434 |
| magface | MI-FGSM+Mask | resize50 | 9/93 (9.7%) | -5.4 [-10.8, -1.1] | 0.724 → 0.389 |
| magface | PGD | blur1 | 5/93 (5.4%) | -37.6 [-47.3, -28.0] | 0.726 → 0.386 |
| magface | MI-FGSM | blur1 | 27/93 (29.0%) | -28.0 [-37.6, -19.4] | 0.726 → 0.251 |
| magface | PGD+Mask | blur1 | 1/93 (1.1%) | -16.1 [-23.7, -9.7] | 0.726 → 0.430 |
| magface | MI-FGSM+Mask | blur1 | 9/93 (9.7%) | -5.4 [-10.8, -1.1] | 0.726 → 0.386 |

### 正常同身份驗證退化與變換後感知品質

| 模型 | 條件 | Eligible / N | Clean TAR | Mean Clean Cosine | 原接受轉不接受 / 原不接受轉接受 |
| --- | --- | ---: | ---: | ---: | ---: |
| arcface | original | 93/100 | 93.0% | 0.687 | 0 / 0 |
| arcface | jpeg75 | 92/100 | 92.0% | 0.676 | 1 / 0 |
| arcface | resize50 | 93/100 | 93.0% | 0.676 | 0 / 0 |
| arcface | blur1 | 93/100 | 93.0% | 0.678 | 0 / 0 |
| facenet | original | 96/100 | 96.0% | 0.732 | 0 / 0 |
| facenet | jpeg75 | 94/100 | 94.0% | 0.715 | 2 / 0 |
| facenet | resize50 | 95/100 | 95.0% | 0.722 | 3 / 2 |
| facenet | blur1 | 93/100 | 93.0% | 0.706 | 3 / 0 |
| adaface | original | 93/100 | 93.0% | 0.636 | 0 / 0 |
| adaface | jpeg75 | 94/100 | 94.0% | 0.640 | 0 / 1 |
| adaface | resize50 | 95/100 | 95.0% | 0.643 | 1 / 3 |
| adaface | blur1 | 95/100 | 95.0% | 0.643 | 2 / 4 |
| mobilefacenet | original | 93/100 | 93.0% | 0.625 | 0 / 0 |
| mobilefacenet | jpeg75 | 93/100 | 93.0% | 0.621 | 0 / 0 |
| mobilefacenet | resize50 | 93/100 | 93.0% | 0.611 | 0 / 0 |
| mobilefacenet | blur1 | 93/100 | 93.0% | 0.612 | 0 / 0 |
| magface | original | 93/100 | 93.0% | 0.739 | 0 / 0 |
| magface | jpeg75 | 93/100 | 93.0% | 0.734 | 0 / 0 |
| magface | resize50 | 93/100 | 93.0% | 0.724 | 0 / 0 |
| magface | blur1 | 93/100 | 93.0% | 0.726 | 0 / 0 |

| 條件 | 方法 | n | SSIM ↑ | LPIPS ↓ | DISTS ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| original | clean_transform | 100 | 1.0000 | 0.0000 | -0.0000 |
| original | PGD | 93 | 0.9682 | 0.0415 | 0.0501 |
| original | MI-FGSM | 93 | 0.9373 | 0.0820 | 0.0676 |
| original | PGD+Mask | 93 | 0.9860 | 0.0143 | 0.0190 |
| original | MI-FGSM+Mask | 93 | 0.9776 | 0.0236 | 0.0249 |
| jpeg75 | clean_transform | 100 | 0.9748 | 0.0094 | 0.0279 |
| jpeg75 | PGD | 93 | 0.9659 | 0.0352 | 0.0389 |
| jpeg75 | MI-FGSM | 93 | 0.9406 | 0.0720 | 0.0582 |
| jpeg75 | PGD+Mask | 93 | 0.9848 | 0.0129 | 0.0154 |
| jpeg75 | MI-FGSM+Mask | 93 | 0.9781 | 0.0209 | 0.0212 |
| resize50 | clean_transform | 100 | 0.9691 | 0.0686 | 0.0687 |
| resize50 | PGD | 93 | 0.9852 | 0.0168 | 0.0300 |
| resize50 | MI-FGSM | 93 | 0.9701 | 0.0437 | 0.0505 |
| resize50 | PGD+Mask | 93 | 0.9933 | 0.0064 | 0.0121 |
| resize50 | MI-FGSM+Mask | 93 | 0.9891 | 0.0122 | 0.0181 |
| blur1 | clean_transform | 100 | 0.9721 | 0.0771 | 0.0723 |
| blur1 | PGD | 93 | 0.9856 | 0.0163 | 0.0311 |
| blur1 | MI-FGSM | 93 | 0.9708 | 0.0429 | 0.0526 |
| blur1 | PGD+Mask | 93 | 0.9934 | 0.0062 | 0.0125 |
| blur1 | MI-FGSM+Mask | 93 | 0.9893 | 0.0118 | 0.0187 |

## 6. Baseline V1 vs Baseline V2 固定評估協定、同身份比較

註：僅納入在 V1 與 V2 兩組協定下皆 clean-eligible 且具對抗分數之共同身份；V1 使用零起點與 `astype(uint8)` 截尾（L∞=11/255），V2 使用非零確定性起點、`padding_mode=zeros` 與 `np.rint` 對稱量化（L∞≤10/255）。差異反映完整協定更新效應。

| 方法 | 模型 | Shared Eligible n | V1 ASR | V2 ASR | V2 − V1 (pp, 95% CI) | Exact McNemar p | Cosine Drop (V1 → V2) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PGD | arcface | 93 | 93/93 (100.0%) | 93/93 (100.0%) | +0.0 [+0.0, +0.0] | 1.00000 | 0.945 → 0.956 |
| PGD | facenet | 89 | 15/89 (16.9%) | 14/89 (15.7%) | -1.1 [-9.0, +6.7] | 1.00000 | 0.211 → 0.218 |
| PGD | adaface | 86 | 41/86 (47.7%) | 37/86 (43.0%) | -4.7 [-15.1, +5.8] | 0.50344 | 0.513 → 0.517 |
| PGD | mobilefacenet | 93 | 22/93 (23.7%) | 22/93 (23.7%) | +0.0 [-7.5, +7.5] | 1.00000 | 0.386 → 0.389 |
| PGD | magface | 93 | 36/93 (38.7%) | 40/93 (43.0%) | +4.3 [-5.4, +14.0] | 0.52347 | 0.516 → 0.526 |
| MI-FGSM | arcface | 93 | 91/93 (97.8%) | 92/93 (98.9%) | +1.1 [-2.2, +4.3] | 1.00000 | 0.740 → 0.732 |
| MI-FGSM | facenet | 89 | 31/89 (34.8%) | 24/89 (27.0%) | -7.9 [-18.0, +2.2] | 0.18925 | 0.301 → 0.281 |
| MI-FGSM | adaface | 86 | 56/86 (65.1%) | 45/86 (52.3%) | -12.8 [-23.3, -2.3] | 0.03469 | 0.561 → 0.542 |
| MI-FGSM | mobilefacenet | 93 | 33/93 (35.5%) | 31/93 (33.3%) | -2.2 [-11.8, +7.5] | 0.82380 | 0.426 → 0.414 |
| MI-FGSM | magface | 93 | 48/93 (51.6%) | 53/93 (57.0%) | +5.4 [-4.3, +15.1] | 0.38331 | 0.579 → 0.574 |
| PGD+Mask | arcface | 93 | 76/93 (81.7%) | 79/93 (84.9%) | +3.2 [-4.3, +10.8] | 0.58105 | 0.671 → 0.668 |
| PGD+Mask | facenet | 89 | 18/89 (20.2%) | 10/89 (11.2%) | -9.0 [-16.9, -1.1] | 0.05737 | 0.220 → 0.204 |
| PGD+Mask | adaface | 86 | 19/86 (22.1%) | 17/86 (19.8%) | -2.3 [-9.3, +3.5] | 0.72656 | 0.431 → 0.417 |
| PGD+Mask | mobilefacenet | 93 | 11/93 (11.8%) | 10/93 (10.8%) | -1.1 [-8.6, +5.4] | 1.00000 | 0.289 → 0.283 |
| PGD+Mask | magface | 93 | 18/93 (19.4%) | 16/93 (17.2%) | -2.2 [-10.8, +6.5] | 0.80362 | 0.441 → 0.432 |
| MI-FGSM+Mask | arcface | 93 | 45/93 (48.4%) | 35/93 (37.6%) | -10.8 [-21.5, +0.0] | 0.08716 | 0.536 → 0.521 |
| MI-FGSM+Mask | facenet | 89 | 24/89 (27.0%) | 15/89 (16.9%) | -10.1 [-19.1, -1.1] | 0.04904 | 0.249 → 0.228 |
| MI-FGSM+Mask | adaface | 86 | 16/86 (18.6%) | 13/86 (15.1%) | -3.5 [-11.6, +4.7] | 0.58105 | 0.425 → 0.398 |
| MI-FGSM+Mask | mobilefacenet | 93 | 10/93 (10.8%) | 6/93 (6.5%) | -4.3 [-11.8, +3.2] | 0.38770 | 0.289 → 0.273 |
| MI-FGSM+Mask | magface | 93 | 17/93 (18.3%) | 14/93 (15.1%) | -3.2 [-11.8, +5.4] | 0.64761 | 0.433 → 0.419 |

## 7. 等面積控制組狀態、已知限制與實際計算成本

- **等面積控制組狀態**：依 Task 3 幾何稽核（見 `results/control_spec_v2/control_spec_audit.json`），既有 Development 20 全圖控制組平均僅 29.3% 落在 ArcFace 有效可微調區域（相較 Landmark-SLIC 97.2%），且僅 K=3 次抽樣。臉部有效面積配平規格（C2, K=5）已完成幾何驗證但保留為後續獨立階段，未阻塞本次 Baseline V2。
- **已知限制**：`buffalo_l/1k3d68.onnx` 缺乏官方語義索引表；MobileFaceNet 與 MagFace Calibration v2 held-out FAR 高於 1%；AdaFace/MagFace 權重由本地 SHA-256 驗證；OOS 228 保持未啟用。

| 階段 | Wall Seconds | 說明 |
| --- | ---: | --- |
| stage_1_preflight | 3.60s | env, assets, splits, calibration, disk & RAM |
| stage_2a_clean_and_masks | 291.06s | 100 clean pairs, 93 masks |
| stage_2b_attack_generation | 17149.70s | 372 newly generated, 28 reused/skipped |
| stage_3_original_eval_and_quality | 1015.37s | 5-model original scores, SSIM/LPIPS/DISTS, pixel & mask verification |
| stage_4_robustness | 3075.85s | conditions=['original', 'jpeg75', 'resize50', 'blur1'] |
| stage_5_to_7_analysis | 3.08s | paired statistics and CSV materialization before report serialization |

磁碟總用量：`39.99 MiB`（`formal/`: 35.69 MiB）。
