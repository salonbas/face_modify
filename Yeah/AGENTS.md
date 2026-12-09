# Yeah 研究規則

- 工作範圍為 `Yeah/` 的 LFW 同身份人臉驗證研究。所有設計、除錯、調參與候選比較限 Development。OOS 228 未啟用，只可核對分割清單與隔離。
- Development 100 Baseline V2 是現行正式基準，V1 是歷史比較。保護兩版正式影像、遮罩、原始 metadata、評估、checksum 與 provenance，以及固定分割、校準、模型 manifest 和本機研究資產。重驗使用唯讀流程。新研究使用獨立版本與輸出，不得覆寫正式成果或自行更動固定設定。
- [研究狀態](docs/RESEARCH_STATUS.md) 指向可引用的原始證據。[V2 協定](docs/BASELINE_V2.md) 定義比較契約，[指標](docs/METRICS.md) 定義統計口徑。數值設定以 [V2 config](configs/lfw_dev_100_baseline_v2.json) 及其列出的門檻與分割為準，模型與前處理以 [manifest](models/checkpoint_manifest.json) 為準。

按任務載入 `.agents/skills/` 下所需 Skill：

- [$experiment](.agents/skills/experiment/SKILL.md) 用於實驗設計、版本、重現與產物驗收。
- [$evaluation](.agents/skills/evaluation/SKILL.md) 用於分母、成對比較、穩健性和結果解讀。
- [$research](.agents/skills/research/SKILL.md) 用於文獻、方向決策、進度和發表證據。
