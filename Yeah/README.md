# Yeah 人臉驗證研究

以 LFW 同身份照片配對研究人臉驗證的轉移效應、感知品質與穩健性。[研究狀態](docs/RESEARCH_STATUS.md) 提供正式成果與教授報告入口，[路線圖](docs/RESEARCH_ROADMAP.md) 記錄下一階段研究。

| 任務 | 入口 |
| --- | --- |
| 取得正式成果或驗證 checksum | [重現與驗證](docs/REPRODUCIBILITY.md) |
| 理解 Development 100 Baseline V2 | [實驗協定](docs/BASELINE_V2.md)、[指標與統計口徑](docs/METRICS.md) |
| 安裝資產及開發 | [環境與資產](docs/REPRODUCIBILITY.md#環境與資產) |
| 在 Codex 使用研究流程 | 以 `Yeah/` 開啟工作區，依 [AGENTS.md](AGENTS.md) 使用所需 Skill |

`advface/` 放共用演算法、評估、模型與 V2 pipeline，`scripts/` 放驗證與資產 CLI。正式結果在 `results/`，凍結分割在 `data/datasets/lfw/evaluation_splits/`。
