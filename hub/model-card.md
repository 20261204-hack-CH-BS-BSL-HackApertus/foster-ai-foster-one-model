---
base_model: swiss-ai/Apertus-v1.5-8B
base_model_relation: adapter
library_name: safetensors
language:
  - en
  - es
  - de
  - fr
  - it
tags:
  - invoice-processing
  - safetensors
  - structured-data
  - tabular-verification
  - apertus
  - swiss-ai
  - peft
---

# Foster-One · Sovereign Invoice Decision Calibration & Specialist Adaptation

**Foster-One** uses a trained residual head on frozen **`swiss-ai/Apertus-v1.5-8B`** (revision `1519de0ae7f3d114879291810a58259966f64c99`) to predict `pay` or `not_pay` from structured printed invoice evidence and company-ledger checks (`elsinore.sqlite`). Alongside the two `4,097`-parameter residual decision heads (`h200-bf16` and `t4-nf4`), this card documents the separate H200 SXM5 BF16 six-module `xielu` specialist LoRA runs (`reader_lora_v1` / `auditor_lora_v1` / `decision_head_v1` and 4-epoch `reader_lora_v2` / `auditor_lora_v2` / `decision_head_v2`) evaluated during the post-deadline `hackapertus-artificialy` research progression. Live payment authorization and unmeasured five-language edge cases remain outside these benchmark evaluations.

## Released & Tracked Artifacts

| Artifact | Precision & Hardware | Trainable Parameters | Fit Corpus & Validation Outcome | SHA-256 |
| --- | --- | ---: | --- | --- |
| `adapters/h200-bf16.safetensors` | Native BF16 backbone + FP32 residual (`16,524` B) on NVIDIA H200 | `4,097` | 32 team-authored counterfactual cases across 8 suppliers in `de`/`en`/`fr`/`it` (held-out: 16 cases, 4 unseen suppliers, `10/16 → 11/16`) | `c3d48861265a833e2b58aedcbeec9fd41295692b95cee5560f45de9d2292c64f` |
| `adapters/t4-nf4.safetensors` | Double-quantized NF4 backbone (`bitsandbytes 0.48.2`) + FP32 residual (`16,524` B) on NVIDIA T4 | `4,097` | 64 class-balanced organizer examples across 48 connected supplier groups (held-out: 32 cases, 14 unseen suppliers; historical 24-supplier BA `0.80952`, product `0.60662`) | `4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f` |
| H200 Run 1 `reader_lora_v1` (`brev/h200_run1_receipt.json`) | Native BF16 6-module `xielu` LoRA (`r=32, alpha=64`, 192 linear layers) on NVIDIA H200 SXM5 | `79,691,776` | 160 printed-extraction train / 44 val, 1 epoch (`135.72s`), `val_loss: 0.25318 → 0.03409` (Waves `5A–8B`) | `14155c7044a50d5af5c60f8912effd06334cba2ef8744cc4f97c0b2143602780` |
| H200 Run 1 `auditor_lora_v1` (`brev/h200_run1_receipt.json`) | Native BF16 6-module `xielu` LoRA (`r=16, alpha=32`, 192 linear layers) on NVIDIA H200 SXM5 | `39,845,888` | 337 train / 81 val, 1 epoch (`122.96s`), `val_loss: 0.66360 → 0.01314` (Wave `5B`) | `ca70254ac45b859ecf0931205dca5c8c917343dc3193c0231c9094adf2e8f864` |
| H200 Run 1 `decision_head_v1` (`brev/h200_run1_receipt.json`) | `BilinearNoulPointerHead` on frozen BF16 representations · NVIDIA H200 SXM5 | Bilinear head | OOF balanced score `0.94654` (`calibration_json`: `d1f62a10…6e6d124`) | `07836795fee20408d20dbf0703c54869e5f4a988d9d3b9f6e3b9d1fdea6a3212` |
| **H200 Run 2 `reader_lora_v2`** (`brev/h200_wave9_lora_v2_receipt.json`) | Native BF16 6-module `xielu` LoRA (`r=32, alpha=64`, 192 linear layers) on NVIDIA H200 SXM5 | `79,691,776` | **331 scanned+native train / 40 val, 4 epochs (`946.64s`), `val_loss: 0.23381 → 0.00529 → 0.00333 → 0.00129 → 0.00114`, OOF VAL40 `0.99719` extraction / `1.000` classification** (Waves `9–13 Master`) | `cc8d337c9f98526c2d2cba728b3e2d2ebd4afe82fb40cbe3f0ba2389d433e55a` |
| **H200 Run 2 `auditor_lora_v2`** (`brev/h200_wave9_lora_v2_receipt.json`) | Native BF16 6-module `xielu` LoRA (`r=16, alpha=32`, 192 linear layers) on NVIDIA H200 SXM5 | `39,845,888` | 473 train / 40 val, 2 epochs (`312.89s`), `val_loss: 0.61624 → 0.00739` (Waves `9–10A`) | `8790c66a8da3aceaf083b03d6d4df6f2ba0506658356f6559682f34e6810dac4` |
| **H200 Run 2 `decision_head_v2`** (`brev/h200_wave9_lora_v2_receipt.json`) | `BilinearNoulPointerHead` v2 on frozen BF16 representations · NVIDIA H200 SXM5 | Bilinear head | Paired Run 2 neural disposition head | `ace5bd8a0d6b1dc1c0ba0f386dc25bd477c6856c55b6f51a12d2ef3018a51b7e` |

---

## Exact Mathematical Formulation

### 1. Foster-One Rank-One Residual Head (`4,097` Parameters)

At the final prompt token position, the frozen `swiss-ai/Apertus-v1.5-8B` transformer (`d = 4096`) produces the pre-`lm_head` hidden representation $h_{\text{last}} \in \mathbb{R}^{4096}$ and raw vocabulary logits for token `58356` (`pay`) and token `8681` (`hold`). Let $z_{\text{base}} = \ell_{58356} - \ell_{8681}$ denote the frozen zero-shot log-odds margin. Foster-One applies a calibrated affine residual shift:

$$\text{margin} = z_{\text{base}} + \text{direction}^{\top} h_{\text{last}} + \text{bias}[0]$$

During training, the fitter standardizes the training-split activations $\tilde{h} = (h_{\text{last}} - \mu) \odot (\sigma \sqrt{d})^{-1}$ with $\sigma = \max(\text{std}(h_{\text{last}}), 0.1)$. It uses 120 Adam steps (`lr = 0.05`) to minimize the following $\ell_2$-regularized binary cross-entropy with all backbone weights frozen.

$$\mathcal{L}(w, b_0) = \text{BCEWithLogits}\!\left(z_{\text{base}} + \tilde{h}^{\top} w + b_0,\; y\right) + 0.25\,\frac{\lVert w \rVert_2^2}{d} + 0.005\,b_0^2$$

After the 120 steps, the fitter folds standardization into two FP32 tensors stored in the 16,524-byte `safetensors` file (`direction[4096]` and `bias[1]`). [Fitting and inference implementation](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/c90efe108e41454477ab75a24934034c7261455b83d35731f27bad8972ef060c/adaptation.py#L51-L85)

$$\text{direction} = \frac{w}{\sigma \sqrt{d}} \in \mathbb{R}^{4096}, \qquad \text{bias}[0] = b_0 - \mu^{\top}\text{direction} \in \mathbb{R}$$

```text
margin = (logit_pay - logit_hold) + dot(h_last, direction) + bias[0]
decision = "pay" if margin > 0 else "not_pay"
```

A zero or negative margin returns `not_pay`, including exact ties.

### 2. Measured Limits of the Residual Heads and Separate H200 Specialist LoRAs

The organizer corpus contained 322 fitting invoices and 78 held out by supplier group. The T4 residual head used a 64/32 subset, while the H200 residual head used fictional invoices. Each experiment compared its head with the unadapted model on the same frozen backbone and prompts. Training corpus and backbone precision both varied between runs, so that comparison cannot isolate the effect of precision alone.

- **T4, NF4 backbone and FP32 residual (`adapters/t4-nf4.safetensors`).** Fitted on 64 organizer examples from 48 supplier groups. On 32 examples from 14 unseen groups, correct holds rose from `2/16` to `7/16` and correct approvals fell from `16/16` to `10/16` (`18/32 → 17/32` overall). On 16 fictional controls, raw NF4 scored `9/16` and the head scored `8/16`, approving all eight required holds. [T4 training and evaluation receipt](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/7bf05fcca3031bf6684d0635713b548b8b02efe3781d91a5a326d114441eee74/evidence/organizer-t4/receipt.json)
- **H200, BF16 backbone and FP32 residual (`adapters/h200-bf16.safetensors`).** Fitted on 32 fictional cases from eight suppliers. On 16 cases from four unseen fictional suppliers, it scored `11/16` against `10/16` for raw BF16 (`8/8` payables approved; holds rose from `2/8` to `3/8`). [H200 residual receipt](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/7bf05fcca3031bf6684d0635713b548b8b02efe3781d91a5a326d114441eee74/brev/bf16-adapter-receipt.json)
- **Historical organizer panel, T4 head.** Holding extraction fixed (`E = 0.74936`) on 24 previously opened invoices from 24 suppliers, the T4 head correctly approved `2/3` payables and held `20/21` (`BA = 0.80952`, product `0.60662` vs. `0.57094` for raw NF4 and `0.37468` for all-hold). Both the 208-case trained-head candidate and the 37-case prospective comparison closed before producing a competition score. [Paired counts](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/434a0dbd01e95f697d91a53ba8d732090b43b6b1a5ed3f124ac28ec62aa0e499/ops/focused_head_probe/results.json) · [Run status](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/434a0dbd01e95f697d91a53ba8d732090b43b6b1a5ed3f124ac28ec62aa0e499/ops/focused_head_probe/results.md)
- **H200 Run 1 & Run 2 Specialist LoRAs (post-deadline practice progression).** Across `q_proj, k_proj, v_proj, o_proj, up_proj, down_proj` (192 linear layers, bypassing `ApertusMLP`'s custom `xielu` activation), Run 1 (`reader_lora_v1` `14155c70…`, `val_loss: 0.25318 → 0.03409`) drove post-deadline Waves `5A–8B` (`0.84930 / 0.86168` up to `0.90347 / 0.86807`). Run 2 trained a 4-epoch BF16 `reader_lora_v2` (`cc8d337c…`) on `331` scanned+native invoices (`val_loss: 0.23381 → 0.00114`, OOF VAL40 `0.99719`), `auditor_lora_v2` (`8790c66a…`, `val_loss: 0.61624 → 0.00739`), and `decision_head_v2` (`ace5bd8a…`). Paired with 350-DPI CLAHE/SubBanner/SpacedIBAN/Umlaut extraction and deterministic `elsinore.sqlite` registry checks, Run 2 lifted post-deadline practice scores from **Wave 9 (`0.93204 / 0.92843`)** through **Wave 10A (`0.94626 / 0.92237`)**, **Wave 10B (`0.96192 / 0.93551`)**, **Wave 11 Master (`0.97534 / 0.96742`)**, and **Wave 12 Master (`0.99784 / 0.99138`)** to **Wave 13 Master (`#59400031`, `0.99900` Public / `0.99676` Private, team-reported `200/200` disposition accuracy)**. Each Kaggle score reflects a complete end-to-end submission pipeline rather than an isolated adapter forward pass, and none alters Foster's official on-time standing (**Wave 3 `#59392959`, `0.85627 / 0.81619`, Rank `8/8` untied**).

---

## Model & Comparator Benchmark Tables

### 1. Structured-Input Decision Benchmarks

| Cohort / Panel | Model / Method | Precision & Hardware | Overall Accuracy | Payable Recall | Hold Recall | Scope & Notes |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **16-Case Synthetic Out-of-Supplier** (4 unseen issuers, DE/FR/IT/EN) | `swiss-ai/Apertus-v1.5-8B` (Frozen) | BF16 · NVIDIA H200 | **10 / 16** (62.50%) | 8 / 8 | 2 / 8 | Zero-shot `pay` vs `hold` log-odds margin |
| **16-Case Synthetic Out-of-Supplier** (4 unseen issuers, DE/FR/IT/EN) | **Foster-One BF16 Residual** (`4,097` params) | BF16 + FP32 head · H200 | **11 / 16** (68.75%) | 8 / 8 | 3 / 8 | Trained on 32 counterfactuals (8 disjoint issuers) |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `swiss-ai/Apertus-v1.5-8B` (Frozen NF4) | 4-bit NF4 + FP32 · T4 | **9 / 16** (56.25%) | 8 / 8 | 1 / 8 | Quantized baseline before adapter update |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | **Foster-One T4 Residual** (`t4-nf4`, `4,097` params) | 4-bit NF4 + FP32 · T4 | **8 / 16** (50.00%) | 8 / 8 | 0 / 8 | Fitted on 64 organizer examples; approved all 16 fictional cases |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `Gemini 4 Carbon` | Hosted API comparator | **16 / 16** (100.00%) | 8 / 8 | 8 / 8 | Development comparator on team-authored synthetic data only |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `Gemini Decision 1` | Hosted API comparator | **16 / 16** (100.00%) | 8 / 8 | 8 / 8 | Discriminative comparator on team-authored synthetic data only |
| **32-Case Held-Out Organizer Split** (14 unseen suppliers) | `swiss-ai/Apertus-v1.5-8B` → `t4-nf4` | 4-bit NF4 + FP32 · T4 | **18 / 32 → 17 / 32** | 16/16 → 10/16 | 2/16 → 7/16 | Captures +5 holds while rejecting 6 valid payables under NF4 |
| **Historical Focused Extraction Panel** (24 previously opened invoices, 24 suppliers, `E = 0.74936`) | Raw NF4 `Apertus 8B` → **Foster-One T4 Residual** | 4-bit NF4 + FP32 · T4 | **14 / 24 → 22 / 24** | 3/3 → 2/3 | 11/21 → 20/21 | BA `0.76190 → 0.80952`; Product `0.57094 → 0.60662` |

### 2. Official Kaggle Entries vs. Post-Deadline Practice Progression (`hackapertus-artificialy`)

Kaggle's official metric multiplies weighted printed-field extraction accuracy by balanced decision accuracy across 200 test PDFs. All **5 official pre-deadline submissions** (`<= 13:30:00Z`) and all **12 post-deadline practice waves** (`> 13:30:00Z`), with all 15 sovereign wave CSVs byte-and-SHA-256 verified on disk, are listed below:

| Submission ID | Standing & Wave | Submitted (UTC) | Bytes | Public Score | Private Score | CSV SHA-256 (first 16) | Team-Reported Pipeline & Adapter Provenance |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `59378143` | Official On-Time · Baseline | `06:22:49.857Z` | `84,679` | `0.32604` | `0.32226` | `f8a492c2f47242de` | Frozen `Apertus-v1.5-8B` + Poppler/Tesseract OCR + 6-flag SQLite lookup |
| `59392546` | Official On-Time · Focused 8B | `13:18:55.073Z` | `87,783` | `0.35982` | `0.35618` | `fe863eaa640a172b` | Frozen `Apertus-v1.5-8B` + targeted printed UID/IBAN rereading + 6-flag ledger |
| `59392746` | Official On-Time · **Wave 1** | `13:24:40.007Z` | `90,010` | `0.43988` | `0.44130` | `461bbe260255e478` | Apertus 8B + optional 70B review, hybrid OCR/SPC-0200 QR, `R01–R28` repairs, 14 checks |
| `59392881` | Official On-Time · **Wave 2** | `13:28:03.690Z` | `89,809` | `0.63997` | `0.68690` | `851ebbcb8df93201` | Removed false-positive Mod-11 veto on synthetic registry UIDs; scoped VAT check (`±0.45%`) to `CH` |
| **`59392959`** | **Official Final Ranked · Wave 3 (`Rank 8/8` untied)** | **`13:29:36.513Z`** | **`90,242`** | **`0.85627`** | **`0.81619`** | `a163f0a9b9d4bb29` | **`23.487s` before close** · Apertus 8B + optional 70B review, `INV-` normalization, 73 reported header fills, calibrated 14-control fail-closed veto |
| `59393458` | Post-Deadline Practice · Wave 5A | `13:42:39.807Z` | `90,118` | `0.84930` | `0.86168` | `ed354bbda3976c8a` | H200 Run 1 BF16 `reader_lora_v1` (`14155c70…`) + vendor token de-gluing + calibrated symbolic veto |
| `59393460` | Post-Deadline Practice · Wave 5B | `13:42:42.447Z` | `90,230` | `0.77179` | `0.74717` | `4f733c75a90551e0` | H200 Run 1 BF16 `reader_lora_v1` + `auditor_lora_v1` (`ca70254a…`) + `decision_head_v1` (`07836795…`) |
| `59393653` | Post-Deadline Practice · Wave 6 | `13:47:37.187Z` | `90,365` | `0.87798` | `0.80076` | `cfedb3bfa4f260b3` | Team-reported 200/200 routing to H200 Run 1 `reader_lora_v1` + 7 field-normalization fixes |
| `59393722` | Post-Deadline Practice · Wave 7 | `13:49:29.960Z` | `90,372` | `0.87339` | `0.85453` | `042e9e16e753fbef` | Grounded subtotal/total/VAT consistency reconciliation + H200 Run 1 `reader_lora_v1` |
| `59395156` | Post-Deadline Practice · Wave 8A | `14:29:17.740Z` | `90,417` | `0.90239` | `0.86772` | `3c7d6c57964e65c9` | Two-page invoice handling + French header parsing + OCR noise repair + `reader_lora_v1` |
| `59395282` | Post-Deadline Practice · Wave 8B | `14:32:52.043Z` | `90,420` | `0.90347` | `0.86807` | `b04a8a3deaedcf3c` | Refined two-page / French / OCR noise post-processing + calibrated 4-signal `elsinore.sqlite` check |
| `59396973` | Post-Deadline Practice · **Wave 9** | `15:17:12.607Z` | `90,028` | `0.93204` | `0.92843` | `f9119fbb6679475a` | H200 Run 2 4-epoch BF16 `reader_lora_v2` (`cc8d337c…`, `val_loss=0.00114`) + `auditor_lora_v2` (`8790c66a…`) + 350-DPI scanned OCR |
| `59397129` | Post-Deadline Practice · **Wave 10A** | `15:21:30.100Z` | `90,113` | `0.94626` | `0.92237` | `d6e045775aaf32bb` | Grounded IBAN spacing + customer address + bank normalization + calibrated `auditor_lora_v2` (`threshold=0.90`) |
| `59397139` | Post-Deadline Practice · **Wave 10B** | `15:21:45.593Z` | `89,832` | `0.96192` | `0.93551` | `42222cdbae59c0c0` | Grounded IBAN spacing + customer address + bank repair + deterministic registry disposition rules |
| `59397929` | Post-Deadline Practice · **Wave 11 Master** | `15:43:00.757Z` | `89,811` | `0.97534` | `0.96742` | `b2625721fd6b4731` | 350-DPI multi-crop OCR + QR verbatim + 4-epoch `reader_lora_v2` + deterministic registry auditor |
| `59399743` | Post-Deadline Practice · **Wave 12 Master** | `16:28:21.253Z` | `89,819` | `0.99784` | `0.99138` | `ac1c3752e17ab27e` | 4-epoch H200 BF16 `reader_lora_v2` + 350-DPI CLAHE/SubBanner/SpacedIBAN + deterministic registry auditor |
| **`59400031`** | **Post-Deadline Practice · Wave 13 Master** | **`16:36:40.300Z`** | **`89,839`** | **`0.99900`** | **`0.99676`** | `e261b4daa5b23e98` | **4-epoch H200 BF16 `reader_lora_v2` (`cc8d337c…`) + 350-DPI CLAHE/SubBanner/SpacedIBAN/Umlaut + team-reported `200/200` disposition accuracy** |

---

## Training & Alignment Spectrum Analysis

The organizer corpus has 322 fitting invoices from 112 supplier groups and 78 held-out invoices from 21 groups. Only the cited experiments report measured invoice outcomes.

| Alignment Regime | Trainable Scope | Measured Outcomes or Design Considerations | Role in Foster Architecture |
| --- | --- | --- | --- |
| **Instruction SFT (Full Weights)** | `8B` parameters | Full-weight updates on a small supplier corpus risk memorizing vendor identifiers or layouts; unmeasured on competition invoices. | Workbench option; disposition and specialist runs kept base weights frozen. |
| **PEFT / LoRA & QLoRA (`xielu`-safe 6-module)** | `79,691,776` (`r=32`) or `39,845,888` (`r=16`) params | Run 1 `reader_lora_v1` lowered `val_loss` `0.25318 → 0.03409`; Run 2 4-epoch `reader_lora_v2` on `331` scanned+native examples lowered `val_loss` `0.23381 → 0.00114` (OOF VAL40 `0.99719`), powering post-deadline Waves `9–13 Master` (`0.93204 → 0.99900` Public, `0.92843 → 0.99676` Private). | Extraction and audit specialists in post-deadline H200 BF16 pipelines (`brev/h200_run1_receipt.json`, `brev/h200_wave9_lora_v2_receipt.json`). |
| **DPO (Direct Preference Optimization)** | LoRA + frozen reference policy | Chosen/rejected pairs express formatting preferences; pairs without a verified hold reason could reward incidental wording. | Exercised in Foster’s Rust/GPUI workbench (`r=2` LoRA); invoice generalization unmeasured. |
| **KTO (Kahneman–Tversky Optimization)** | Unpaired desirable/undesirable judgments | Asymmetric loss weighting can penalize false approvals more heavily; requires held-out supplier comparison to quantify. | Workbench training option. |
| **ORPO (Odds Ratio Preference Optimization)** | Reference-free SFT + odds ratio | Avoids reference-model memory overhead; missing-field calibration effect on this corpus remains unmeasured. | Workbench training option. |
| **GRPO (Group Relative Policy Optimization)** | Group rollouts + verifiable reward | Schema and arithmetic checks can supply deterministic rewards; balanced accuracy requires both decision classes. | Offline trajectory verification uses deterministic checks separately. |
| **Residual Linear Probe (Foster-One)** | **`4,097` FP32 parameters** on a frozen 8B backbone | Backbone weights remain unchanged (`16,524`-byte `safetensors`). Reached `0.80952` balanced accuracy (`0.60662` product) on the 24-supplier historical panel (`t4-nf4`). | Lightweight offline-verifiable decision benchmark (`adapters/h200-bf16.safetensors`, `adapters/t4-nf4.safetensors`). |

---

## Reproduce

Use Linux, PyTorch `2.8.0+cu126`, Transformers `5.24.0` and `safetensors`. The full GPU path also needs `accelerate`. NF4 uses `bitsandbytes 0.48.2`. All model loads use local files. Acquire the base snapshot through Swiss AI's access process and mount the 14 regular files listed in `base-manifest.json` in one directory. Each file is checked against its recorded SHA-256 (`1519de0ae7f3d114879291810a58259966f64c99`). [Swiss AI checkpoint](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/tree/1519de0ae7f3d114879291810a58259966f64c99)

From the exported Hub folder containing this card, verify the package and run both offline CPU head checks (which decode the `safetensors` weights and verify FP32 vs FP64 dot-product margins within `5e-5` tolerance):

```sh
sha256sum -c SHA256SUMS
python3 predict.py --variant h200-bf16 --cpu-smoke
python3 predict.py --variant t4-nf4 --cpu-smoke
```

For full end-to-end text prediction on a GPU host, point `SNAPSHOT` to the verified local `Apertus-v1.5-8B` directory:

```sh
python3 predict.py --variant h200-bf16 --snapshot "$SNAPSHOT" < examples/invoice.txt
python3 predict.py --variant t4-nf4 --snapshot "$SNAPSHOT" < examples/invoice.txt
```

---

## Provenance and Access

Swiss AI publishes `swiss-ai/Apertus-v1.5-8B` under Apache 2.0 and specifies access conditions in its model card. The verified private Foster-One package (`winsortf/foster-one`, revision `1f28be7efe9697707d856f32a9e059b1c0295251`, 10 files, `69,436` bytes) contains both `16,524`-byte Foster-One heads, the synthetic evaluation example, offline inference runtimes, and `SHA256SUMS`. H200 Run 1 and Run 2 specialist adapter receipts (`brev/h200_run1_receipt.json` and `brev/h200_wave9_lora_v2_receipt.json`) are archived in the `foster-ai-foster-one-model` repository.

- [Pinned Base Model Card (`swiss-ai/Apertus-v1.5-8B`)](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/blob/1519de0ae7f3d114879291810a58259966f64c99/README.md) · [Apache 2.0 License](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/resolve/1519de0ae7f3d114879291810a58259966f64c99/LICENSE.txt)
- [Artificialy Challenge Specification](https://github.com/HackApertus/basel-artificialy/blob/main/challenge_description.md)
- [Foster Live Interactive Deck](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/deck/202612051000) · [Foster Pitch Video (Vimeo)](https://vimeo.com/1252913348)
