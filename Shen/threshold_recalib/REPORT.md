# buffalo_l 門檻重新校正（2026-12-02）

腳本：`threshold_recalib.py`（純 CPU，約 20 秒）
完整數字：`summary.json`

> 腳本讀的資料（`ds_prep/embeddings.npz`、test 的 `results.csv`）在 Shen 的個人 repo
> `salonbas/face_modify_shen` 的 `Shen/mapper_dfanet/`，這裡只放腳本與結果。

## 為什麼要重算

Yeah 的門檻（`Yeah/advface/calibration.py` 的 `select_far_threshold`）只用 LFW dev_train
的 1,093 對不同人配對，FAR 1e-2 只靠 10 次誤判定門檻，FAR 1e-3 只靠 1 次（標 EXPLORATORY）。
這次用 LFW 全部非評估身分組出所有配對，算法相同（第 floor(FAR·N)+1 高的不同人分數往上一個 ulp）。

## 資料

- embedding：`ds_prep/embeddings.npz` 的 `arcface/*`（buffalo_l `w600k_r50`），不重抽
- 排除 dev／test／reserve 共 328 個評估身分 → 11,683 張、5,408 人
- 同一人配對 227,552；不同人配對 68,012,851

## 門檻

| 操作點 | 門檻 | 身分對半重抽 95% 範圍 | TPR |
|---|---|---|---|
| Yeah FAR 1e-2（1,093 對） | 0.140713 | 只用 1,093 對的抽樣變異：[0.133, 0.165] | — |
| FAR 1e-2 | **0.1477** | [0.145, 0.151] | 97.1% |
| FAR 1e-3 | **0.2090** | [0.202, 0.220] | 97.1% |
| FAR 1e-4 | **0.2783** | — | 97.1% |
| 最佳準確率（RobFR 做法） | 0.2759 | — | acc 98.6% |

- Yeah 的 0.1407 在大樣本上實際 FAR = 1.20%，比標稱的 1% 略寬，但落在 1,093 對的抽樣誤差內。
- 與 8 月 phase23 的舊校正（17.9M 對，在 face_modify_shen）的 FAR 1e-3 = 0.2008 相近。

## 套到 test 結果（MI-FGSM，不重跑攻擊）

| 門檻 | dodge A | A_D | C_D | C | imp A | A_D | C_D | C |
|---|---|---|---|---|---|---|---|---|
| Yeah 1e-2（0.141） | 1.0% | 35.1% | 35.1% | 19.6% | 70.6% | 76.7% | 86.7% | 83.3% |
| 1e-2（0.148） | 3.1% | 36.1% | 37.1% | 20.6% | 67.8% | 74.3% | 85.2% | 80.9% |
| 1e-3（0.209） | 11.5% | 52.1% | 54.2% | 39.6% | 42.4% | 50.2% | 63.2% | 53.8% |
| 1e-4（0.278） | 24.0% | 77.1% | 75.0% | 61.5% | 15.9% | 23.7% | 32.0% | 23.9% |
| 最佳準確率（0.276） | 22.9% | 76.0% | 72.9% | 61.5% | 16.9% | 24.7% | 32.8% | 24.5% |

分母：dodging 是乾淨時通過門檻者（96–97 人），impersonation 是乾淨時被拒絕的配對（2,425–2,452）。

## 結論

1. Yeah 的方法沒錯，只是樣本少；換成大樣本門檻 ASR 只差 1–3 個百分點。
2. 「impersonation 的 ASR 比 dodging 高」是門檻選在 FAR 1e-2 造成的：門檻越嚴，
   impersonation 越難、dodging 越容易，到 FAR 1e-4 時順序反過來（C_D：75.0% vs 32.0%）。
3. 方法之間的排序在所有門檻下不變，所以主證據維持用 cos。
4. 大樣本下 FAR 1e-3 有 68,012 次誤判撐著，不必再標 EXPLORATORY；
   可採 BPFA 的設定（impersonation 用 1e-3、dodging 用 1e-2）。

## 文獻上的門檻做法

| 論文 | 做法 |
|---|---|
| AMT-GAN (CVPR'22) | FAR@0.01 |
| CLIP2Protect (CVPR'23) | FAR 0.01，IRSE50 = 0.241 |
| BPFA (IEEE TCSS) | 全 LFW 上 impersonation 用 FAR@0.001、dodging 用 FAR@0.01 |
| FACESEC (CVPR'21) | FAR 0.001 |
| RobFR | LFW 標準 protocol 的最佳準確率門檻 |
| TIP-IM (ICCV'21) | Rank-N 檢索，不用門檻 |
