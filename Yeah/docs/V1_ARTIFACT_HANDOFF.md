# V1 成果取得、校驗與保存

2026-12-09。稽核基準為本機 `cd3475c698d0bf34bef9c7211336d5daa5a71000` 與 GitHub main `d4cbd60b467d428e1022bbcfd8ae1f9584a6d2bc`。兩者的 `Yeah/` Git tree 內容相同。

## 取得 Git 已交付的成果

具有專案讀取權限的組員可建立乾淨 checkout。交付分支包含正式紀錄、摘要、原始 checksum 與補充分析。

```sh
git clone --single-branch --branch codex/v1-artifact-audit git@github.com:salonbas/face_modify.git face_modify-v1
cd face_modify-v1/Yeah
```

V1 的 [正式分析](../results/transfer/lfw_dev_100_five_model_v1/analysis_2026_11_14/REPORT.md)、[12 月補充研究](../results/transfer/lfw_dev_100_five_model_v1/followup_2026_12_02/REPORT.md)及 [Dev20 v3 摘要](../results/transfer/lfw_attack_dev_20_four_method_v3/summary.json)可直接使用。從上述目錄驗證 Git 交付的 778 筆 V1 正式檔案：

```sh
cd results/transfer/lfw_dev_100_five_model_v1
manifest=analysis_2026_11_14/formal_sha256.txt
awk '$2 !~ /[.]png$/ {print}' "$manifest" | shasum -a 256 -c -
```

這個指令只適用於檢查 Git 子集。取得獲准使用的原始 PNG 後，須保留 manifest 中的 `formal/<method>/images/` 路徑，從同一工作目錄執行完整校驗：

```sh
shasum -a 256 -c analysis_2026_11_14/formal_sha256.txt
```

應有 1,150 筆通過。校驗只讀取已保存的 bytes，可離線執行。Dev20 歷史清單的路徑以 `Yeah/` 為基準，從該目錄執行 `shasum -a 256 -c docs/FORMAL_PNG_SHA256.txt`。目前會報告缺檔。

## 稽核結果

表中容量為普通檔邏輯 bytes，排除 Finder 的 `.DS_Store`。追蹤數以完整路徑為準。缺失欄以現存原始 manifest 或 Git 路徑為準。

| 範圍 | 本機檔數 | 本機 bytes | Git 路徑數 | 缺失或未追蹤 |
| --- | ---: | ---: | ---: | --- |
| Development 100 V1 原始 manifest | 1,150 | 37,107,777 | 778 | 本機 0 缺失、0 不符。372 張 PNG 共 35,729,216 bytes 未追蹤 |
| V1 正式目錄含日誌 | 1,152 | 38,497,366 | 778 | 另有 2 份本機日誌不在 manifest |
| V1 11 月分析 | 8 | 362,679 | 8 | 0 |
| V1 12 月補充研究 | 41 | 4,110,752 | 25 | 16 份 partial checkpoint 留在本機 |
| Dev20 baseline v2 清單 | 0 | 0 | 0 | 40 張 canonical PNG 缺失 |
| Dev20 formal v3 結果目錄 | 89 | 209,851 | 89 | 清單另有 40 張 canonical PNG 缺失 |
| Dev20 momentum ablation | 11 | 11,856 | 11 | Git 紀錄齊備，未定位獨立圖像封存 |
| Calibration v1/v2 | 27 | 3,804,888 | 27 | 0 |
| Control geometry | 4 | 50,472 | 4 | 0 |
| Gradient diagnostics regression | 2 | 9,249 | 2 | 完整 trajectory 未定位 |
| Smoke 與 acceptance | 184 | 2,649,337 | 0 | 本機診斷，含 28 張 PNG 與 9 份 masks 目錄檔案（9,498 bytes） |
| 研究文件與報告 | 54 | 5,144,085 | 54 | 0，稽核基準含既有報告資產 |
| 歷史封存文件 | 11 | 53,219 | 11 | 0 |

V1 的 PGD、MI-FGSM、PGD+Mask、MI-FGSM+Mask 各有 93 張 PNG、93 份 artifact metadata、100 份 evaluation records。另有 6 份 run/summary JSON。

Dev20 v3 的 Michelle Collins PGD+Mask 有兩個既有報告別名，兩者均與同一條 canonical digest 相符。別名在 `docs/reports/meeting_2026_09_30/assets/B_adv.png` 與 `docs/reports/meeting_2026_09_30/assets/comparison/michelle_collins_archived_mask_B_adv.png`，原始目錄仍缺該路徑。本次未找到其餘 79 個 digest 對應的檔案。舊清單涵蓋 v3 的兩種 masked 方法，不能用它確認 v3 其他方法圖片的完整性。既有報告另有遮罩圖例。V1 原始 manifest 未列獨立遮罩陣列，本機 smoke 遮罩不能替代正式遮罩。

研究索引還引用早期 PGD robustness、PGD/MI-FGSM transfer、perceptual v2、5 人 mask ablation，這些目錄在本機與 GitHub 均未找到。既有摘要、引用與圖例仍可從 [研究狀態](RESEARCH_STATUS.md)及報告追溯。補充研究的 runtime manifest 24 項全數校驗通過，共 1,144,158,992 bytes，包含權重、快取與第三方來源，保留原有取得方式。

## 影像共享 blocker 與保存流程

現有 [LFW 來源紀錄](../data/datasets/lfw/README.md)與 [資產來源表](REPRODUCIBILITY.md)未提供足以涵蓋人臉衍生 PNG 或個體遮罩的團隊再散布授權。V1 PNG 仍在原本機位置，尚無核准下載位置。Dev20 另缺 canonical bytes，須由持有舊備份的成員按原清單核對。GitHub 存取權、私人儲存與容量都無法代替資料授權。

取得書面授權後，由資料管理者登記授權範圍、核准成員、保存期限、實際容量與下載位置。使用團隊具名讀取 ACL、版本保留及可核對復原副本的儲存位置。依 manifest 的相對路徑封存核准項目，先在來源主機校驗，再用具讀取權限的團隊帳號下載至乾淨 checkout，對原始 manifest 逐檔校驗。將下載位置、覆蓋範圍、最後校驗日期與未交付項目補記在此頁。原始 LFW、第三方權重、快取及原始日誌各依其來源與使用條款處理。

後續正式版本應同時保存原始 manifest、摘要、逐筆紀錄及獲准共享的封存位置。交付驗收分別記錄乾淨 checkout 能校驗的 Git 子集，以及授權帳號可復原並校驗的完整集合。遇到缺失或 digest 不符，保留既有證據並登記差異。
