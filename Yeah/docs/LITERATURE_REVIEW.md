# 文獻回顧與研究定位（2026-12-03）

文獻核對日期：2026-12-03。本文件整理本專題的代表性文獻與研究定位，源自 12/03 Meeting 第七章的文獻資料；並非完整系統性文獻回顧。文獻結果皆依作者自身的實驗條件解讀，不得與本專題 ASR 直接排名。已採用指技術或概念已在專題中使用，不代表已完整重現原論文。研究狀態以 RESEARCH_STATUS.md 為準；研究方向與後續規劃以經確認的 RESEARCH_ROADMAP.md 為準。

## 研究定位與文獻概覽

**研究主軸：人臉辨識影響、影像感知品質與穩健性的多目標實證分析。**

既有文獻已涵蓋基礎演算法、人臉區域遮罩、跨模型轉移、感知品質、變換穩健性、評估框架，甚至多目標最佳化與等面積區域比較。專題不必以每個組件都是全新方法為目標；先建立可比較、可重現的研究證據，再決定是否發展新方法。

### 研究地圖

| 研究面向 | 代表文獻 | 本專題狀態 |
|---|---|---|
| 人臉驗證模型與資料 | LFW；ArcFace、FaceNet、AdaFace、MobileFaceNets、MagFace | 已採用 |
| 基礎對抗方法 | Madry 2018；Dong 2018 | 已採用 PGD、MI-FGSM |
| 超像素與局部遮罩 | Achanta 2012；Lin 2023 | 已採用 SLIC 與 Landmark-SLIC 概念 |
| 跨模型轉移 | FaceSec 2021；DPA 2025；ADIT 2026 | 已完成五模型評估；後兩者為相關文獻，未實作 |
| 感知品質 | SSIM 2004；LPIPS 2018；DISTS 2022 | 已採用三指標；未完成人因驗證 |
| 影像處理穩健性 | EOT 2018；Lin 2023 | 已重評 JPEG、Resize、Blur；未實作 EOT、未做實體測試 |
| 公平控制與評估 | FaceSec 2021；George 2026 | C1/C2 幾何控制完成；效果比較待驗證 |
| 多目標取捨 | Adv-Attribute 2022；MOS-Attack 2025 | 既有四方法有初步取捨觀察；完整 Pareto 實證待研究 |

### 與本專題最相關的四篇

- **Lin et al., IEEE Access 2023**：Landmark + 超像素與 SSIM/ASR 取捨已有直接先例。本專題沿用概念，擴展多模型與多品質指標評估。
- **Jia et al., NeurIPS 2022（Adv-Attribute）**：已明確平衡隱蔽性與辨識效果，並討論 Pareto-stationary 解。本專題不同處是像素域、同身份 dodging 與實證取捨分析，而非該文的語意屬性生成與 impersonation。
- **Tong et al., CVPR 2021（FaceSec）**：人臉辨識穩健性評估框架本身已有研究先例；本專題聚焦感知品質、轉移性及空間控制的關係，而非重建完整 FaceSec。
- **George et al., CVPR 2026**：已使用臉部覆蓋比例標準化與等面積、等強度的臉部/背景比較。本專題的 C2 是 ArcFace 對齊雙線性取樣支撐內原圖像素數配平，研究問題及面積定義不同；但不能宣稱等面積公平比較的概念是首次提出。

### 我們已有的初步證據（V1 歷史結果）

| 方法 | 黑箱平均 ASR（共同83人） | SSIM（93張/方法） | LPIPS（93張/方法） | DISTS（93張/方法） |
|---|---:|---:|---:|---:|
| PGD | 32.8% | 0.9683 | 0.0412 | 0.0494 |
| MI-FGSM | 47.9% | 0.9356 | 0.0839 | 0.0698 |
| PGD+Mask | 18.7% | 0.9859 | 0.0143 | 0.0190 |
| MI-FGSM+Mask | 19.0% | 0.9767 | 0.0249 | 0.0257 |

這些結果支持存在取捨，但 ASR 與品質目前樣本範圍不同，不能稱為已完成的 Pareto Frontier；正式分析須統一樣本範圍。感知指標不等於人眼不可察覺。V2 正式結果尚未在目前權威報告確認。

### 研究定位與教授討論

**方向 A（目前優先建議）：完整實證型專題。** 完成可靠基準驗收、控制組比較、共同樣本下的多目標取捨與不確定性分析，以及預先規劃的獨立驗證。核心是釐清影像感知品質、辨識影響及穩健性之間的關係；不是追求單一指標的最高值。現階段不必承諾新演算法。

**方向 B（可選延伸）：原創方法型研究。** 在 A 的基礎與教授同意下，再確認是否存在可驗證的實質方法差異、是否值得開發新的遮罩模組或其他方法，以及相關文獻比較是否充分。CoST 只是暫定構想，不是已完成或已證明新穎的成果。

**希望教授協助確認：**

1. 以畢業專題要求而言，完整、可重現的多模型多目標實證研究，是否足以作為主要貢獻？
2. 是否需要提出新的演算法/遮罩模組，還是研究問題、控制變因與系統性分析已可構成適當的專題特色？
3. 是否同意優先完成 A，待研究結果、時間與資源允許時再決定是否延伸 B？

## 代表文獻資料

### 基礎演算法與空間表示

**Madry et al. — Towards Deep Learning Models Resistant to Adversarial Attacks**（ICLR 2018）
- 大綱：以受限擾動下的最佳化問題研究模型穩健性，PGD 是其重要評估工具。
- 主要結果：論文展示以強一階對抗評估與對抗訓練建立經驗性穩健性的研究框架。
- 專題關係：已採用 PGD 作為比較方法，任務與原文影像分類不同，未重現原文的對抗訓練。
- https://arxiv.org/abs/1706.06083

**Dong et al. — Boosting Adversarial Attacks with Momentum**（CVPR 2018）
- 大綱：研究動量式迭代方法及跨模型轉移。
- 主要結果：作者報告動量改善轉移表現，方法於 NIPS 2017 的 targeted 與 non-targeted 對抗競賽獲第一名。
- 專題關係：已採用 MI-FGSM，比較有無空間遮罩；不代表重現競賽任務或結果。
- https://doi.org/10.1109/CVPR.2018.00957

**Achanta et al. — SLIC Superpixels Compared to State-of-the-Art Superpixel Methods**（IEEE TPAMI 2012）
- 大綱：提出 SLIC 超像素分割，並比較邊界貼合、速度、記憶體與分割效能。
- 主要結果：作者報告 SLIC 在分割品質與計算效率間有良好表現。
- 專題關係：已採用 SLIC 作為空間區域表示，不是本專題原創分割法。
- https://doi.org/10.1109/TPAMI.2012.120

**Lin, Chen, Ng & Lin — Invisible Adversarial Attacks on Deep Learning-Based Face Recognition Models**（IEEE Access 2023, 11:51567–51577）
- 大綱：利用人臉 landmark 與超像素產生空間遮罩，考量對抗圖片的視覺相似性。
- 主要結果：作者報告 SSIM 較高、伴隨少量 ASR 代價，並驗證列印/重新拍攝的實體情境。
- 專題關係：直接研究基礎；已採用 Landmark-SLIC 概念，擴展多模型、SSIM/LPIPS/DISTS、數位影像處理與控制研究。本專題不是完整重現，亦未做該實體實驗。
- https://doi.org/10.1109/ACCESS.2023.3279488
- 閱讀範圍：出版摘要與可取得的公開摘錄，未完成全文逐表核對。

### 模型與資料

| 文獻 | 大綱與主要貢獻 | 專題採用 |
|---|---|---|
| Huang et al., Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments, UMass TR 07-49 (2007) | 非受控環境的人臉資料與配對辨識研究 | LFW；使用自訂且隔離的 Development/OOS 規格，不宣稱等同官方完整 pair benchmark |
| Schroff et al., FaceNet: A Unified Embedding for Face Recognition and Clustering, CVPR 2015 | 統一的人臉嵌入表示，可用於辨識、驗證與分群 | FaceNet 評估模型 |
| Deng et al., ArcFace: Additive Angular Margin Loss for Deep Face Recognition, CVPR 2019 | 角度邊際訓練目標，提升人臉特徵判別能力 | ArcFace 白箱來源與評估模型 |
| Chen et al., MobileFaceNets: Efficient CNNs for Accurate Real-Time Face Verification on Mobile Devices, 2018 | 輕量人臉驗證網路，適合行動及嵌入式裝置 | MobileFaceNet 評估模型 |
| Meng et al., MagFace: A Universal Representation for Face Recognition and Quality Assessment, CVPR 2021 | 結合辨識表示與人臉特徵品質資訊 | MagFace 評估模型；不是 LPIPS 等感知品質的替代品 |
| Kim et al., AdaFace: Quality Adaptive Margin for Face Recognition, CVPR 2022 | 依影像品質調整訓練邊際，改善不同品質人臉的辨識 | AdaFace 評估模型 |

- LFW：https://www.tensorflow.org/datasets/catalog/lfw （含原始技術報告書目）
- FaceNet：https://openaccess.thecvf.com/content_cvpr_2015/html/Schroff_FaceNet_A_Unified_2015_CVPR_paper.html
- ArcFace：https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html
- MobileFaceNets：https://arxiv.org/abs/1804.07573
- MagFace：https://openaccess.thecvf.com/content/CVPR2021/html/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.html
- AdaFace：https://openaccess.thecvf.com/content/CVPR2022/html/Kim_AdaFace_Quality_Adaptive_Margin_for_Face_Recognition_CVPR_2022_paper.html

模型原始論文不是本專題實際權重的完整 provenance；具體 checkpoint 與前處理以專題 calibration 規格為準。亦不將五模型當成彼此完全獨立的研究樣本。

### 感知品質與影像處理

**Wang et al. — Image Quality Assessment: From Error Visibility to Structural Similarity**（IEEE TIP 2004）
- 大綱/結果：以亮度、對比與結構相似性評估影像，作者以 JPEG/JPEG2000 影像及主觀評分檢驗指標。
- 專題關係：已使用 SSIM；相同影像理想值 1。
- https://doi.org/10.1109/TIP.2003.819861

**Zhang et al. — The Unreasonable Effectiveness of Deep Features as a Perceptual Metric**（CVPR 2018）
- 大綱/結果：以人類感知判斷檢驗深度特徵距離，作者報告其相較傳統指標能捕捉更多感知差異。
- 專題關係：已使用 LPIPS，理想值 0；不能直接轉換為人眼辨識機率。
- https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html

**Ding et al. — Image Quality Assessment: Unifying Structure and Texture Similarity**（IEEE TPAMI 2022，2020 online）
- 大綱/結果：整合深度特徵的結構與紋理相似性，提供對部分紋理變化較有容忍性的品質度量。
- 專題關係：已使用 DISTS，理想值 0；與 SSIM/LPIPS 互補，非直接人因測試。
- https://doi.org/10.1109/TPAMI.2020.3045810

**Athalye et al. — Synthesizing Robust Adversarial Examples**（ICML 2018）
- 大綱/結果：研究多種變換下的對抗穩健性（EOT）；作者展示受變換影響的二維影像與實體物件研究結果。
- 專題關係：相關研究而非已採用的方法。本專題只對既有 PNG 進行固定影像處理重評，不等同 EOT 或物理實驗。
- https://proceedings.mlr.press/v80/athalye18b.html

### 相關研究：跨模型、公平評估與多目標

**Tong et al. — FaceSec: A Fine-Grained Robustness Evaluation Framework for Face Recognition Systems**（CVPR 2021）
- 大綱：依擾動形式、系統知識、研究目標及能力四個面向建立人臉穩健性評估。
- 主要結果：作者指出模型架構知識及擾動類型對實驗結果有重要影響，不同設定的結論不必然一致。
- 專題關係：我們也明確定義 dodging、白箱來源與黑箱評估、空間及擾動預算，但未使用 FaceSec 程式框架。提供「評估框架亦可構成研究貢獻」的文獻先例。
- https://openaccess.thecvf.com/content/CVPR2021/html/Tong_FaceSec_A_Fine-Grained_Robustness_Evaluation_Framework_for_Face_Recognition_Systems_CVPR_2021_paper.html

**Zhou et al. — Improving the Transferability of Adversarial Attacks on Face Recognition with Diverse Parameters Augmentation**（CVPR 2025）
- 大綱/結果：透過 surrogate 參數多樣性研究跨模型轉移，作者報告轉移效能改善。
- 專題關係：相關轉移研究，未實作 DPA；本專題目前以固定 ArcFace 來源比較歷史基準，不直接比較其 ASR。
- https://openaccess.thecvf.com/content/CVPR2025/html/Zhou_Improving_the_Transferability_of_Adversarial_Attacks_on_Face_Recognition_with_CVPR_2025_paper.html

**Jia et al. — Adv-Attribute: Inconspicuous and Transferable Adversarial Attack on Face Recognition**（NeurIPS 2022）
- 大綱：StyleGAN 語意屬性研究，使用多目標最佳化平衡隱蔽性與辨識影響；正文 §3.3、Fig.4 討論 Pareto-stationary 解。
- 主要結果：作者在 FFHQ、CelebA-HQ 的 impersonation 實驗報告其方法優於表1中的比較方法，並呈現視覺品質；不是同身份 dodging 的直接可比數據。
- 專題關係：最直接的多目標概念先例之一。未實作；我們目前偏向實證層級的品質/轉移取捨，而非語意生成法。不可宣稱多目標或 Pareto 概念原創。
- https://proceedings.neurips.cc/paper_files/paper/2022/hash/dccbeb7a8df3065c4646928985edf435-Abstract-Conference.html
- 全文：https://proceedings.neurips.cc/paper_files/paper/2022/file/dccbeb7a8df3065c4646928985edf435-Paper-Conference.pdf
- 閱讀範圍：摘要、方法相關段落、Fig.4、Table 1（PDF第5、7頁）。

**Guo et al. — MOS-Attack: A Scalable Multi-objective Adversarial Attack Framework**（CVPR 2025）
- 大綱/結果：研究多種 surrogate loss 的關係，以多目標架構尋找解集；不是專為人臉感知品質與 ASR 的雙目標評估設計。
- 專題關係：相關方法學先例，未實作。區分方法內的多目標最佳化與本專題的實證取捨分析。
- https://arxiv.org/abs/2501.07251

**Transferable adversarial attacks against face recognition via region-focused distillation（ADIT）**（Applied Soft Computing 2026）
- 大綱：動態區域遮罩、蒸餾與影像生成相關方法，聚焦轉移效能及視覺表現。
- 主要結果：出版摘要報告相對 GIFT 平均 ASR 提升 6.11 個百分點（其自身驗證設定）。
- 專題關係：相關新方法，未實作；自適應區域與轉移效能的研究已有直接先例。摘要不足以確認其完整空間/品質比較協定。
- https://www.sciencedirect.com/science/article/pii/S1568494626011610
- 閱讀範圍：出版社摘要；不做全文層級的新穎性結論。

**George et al. — From Measurement to Mitigation: Quantifying and Reducing Identity Leakage in Image Representation Encoders with Linear Subspace Removal**（CVPR 2026）
- 大綱：研究一般視覺編碼器的身份資訊洩漏，建立低 FAR 驗證、臉部/背景歸因與等面積控制評估。
- 主要結果：作者報告人臉辨識模型偏重臉部，而非專用人臉編碼器在其壓力測試中更容易偏重背景；並研究身份子空間移除與非生物辨識用途保留。§3.2、4.4、附錄 D 明確使用臉部覆蓋比例標準化和等面積、等強度的區域比較。
- 專題關係：相關公平比較先例，未實作。C2 的 ArcFace 雙線性取樣支撐內原圖像素數與該文 face coverage/face-background occlusion 定義不同，尚無法據此宣稱 C2 首創。C2 目前只完成幾何匹配，仍有總面積、插值權重與凸包重疊等差異。
- https://arxiv.org/abs/2604.05296
- 全文：https://arxiv.org/html/2604.05296v1 （已查閱摘要、§3.2、4.4、附錄 D 相關段落；CVPR 2026 出版紀錄另已核對）

## 文獻結論與限制

已有研究涉及感知品質、轉移、Pareto 解及等面積控制。因此不是「既有文獻全都只降低相似度」，也不能主張研究組合必然首創。可提出的專題特色是明確限定任務下的可靠多目標實證分析，以及對有效面積混淆變因的具體研究。是否具有學術新穎性仍需要更完整文獻比較與實驗證據；是否符合畢業要求由教授與系上規定確認。本文件保留 Meeting 提出的研究定位建議，不宣布研究主題正式變更。正式成果引用仍以專題權威檔案為準。
