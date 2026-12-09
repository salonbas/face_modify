---
name: experiment
description: Plan, version, reproduce, or verify Yeah LFW Development experiments and stored Baseline V1/V2 artifacts. Use for protocol changes, asset setup, preflight, and integrity acceptance.
---

- 從 [現行協定](../../../docs/BASELINE_V2.md) 與 [凍結設定](../../../configs/lfw_dev_100_baseline_v2.json) 確認比較版本。開工前固定身份與輸入、模型與門檻、方法與控制組、預算、失敗處理和輸出目錄。使用 [split audit](../../../data/datasets/lfw/evaluation_splits/v2/audit.json) 核對 cohort 隔離。
- 以 [資產與驗證操作](../../../docs/REPRODUCIBILITY.md) 選擇所需檢查。成果交接先驗 manifest，需驗證尺寸、遮罩外不變與像素預算時才以本機 Development 原圖執行 V2 verifier。
- 保存設定與程式版本、輸入及模型 hashes、PNG 與逐張 metadata、評估與 checksum。重用 PNG 前核對原始 provenance；遇到缺失或 digest 不符時保留原檔並記錄差異。基準及其重現入口留給固定版本，新方法寫到獨立路徑。
