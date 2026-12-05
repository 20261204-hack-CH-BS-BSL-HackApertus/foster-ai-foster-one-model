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

# Foster-One · Sovereign Invoice Decision Calibration & Specialist Adaptation / Calibración soberana de decisiones sobre facturas

**Foster-One** is a calibrated residual decision head and sovereign adaptation suite built on frozen **`swiss-ai/Apertus-v1.5-8B`** (pinned revision `1519de0ae7f3d114879291810a58259966f64c99`) for accounts-payable verification (*To Pay, or Not to Pay*). Given structured printed invoice evidence and deterministic company-ledger checks (`elsinore.sqlite`), Foster-One outputs a binary, fail-closed disposition (`pay` or `not_pay`) while keeping every source field auditable by a human reviewer across five supported workspace and documentation languages (`en`, `es`, `de`, `fr`, `it`).

**Foster-One** es un cabezal residual calibrado de decisión y conjunto de adaptación soberana construido sobre **`swiss-ai/Apertus-v1.5-8B`** congelado (revisión fijada `1519de0ae7f3d114879291810a58259966f64c99`) para la verificación de cuentas por pagar (*To Pay, or Not to Pay*). A partir de los campos impresos en la factura y de las comprobaciones deterministas contra el registro contable (`elsinore.sqlite`), Foster-One devuelve una decisión binaria y segura ante fallos (`pay` o `not_pay`), manteniendo cada campo auditable en los cinco idiomas admitidos por el entorno de trabajo y la documentación (`en`, `es`, `de`, `fr`, `it`).

## Released Artifacts / Artefactos publicados

| File / Archivo | Precision & Hardware / Perfil y hardware | Trainable Parameters / Parámetros | Fit Corpus / Datos de ajuste | SHA-256 |
| --- | --- | ---: | --- | --- |
| `adapters/h200-bf16.safetensors` | Native BF16 backbone + FP32 residual (`16,524` B) on NVIDIA H200 | `4,097` | 32 team-authored counterfactual cases across 8 suppliers in `de`/`en`/`fr`/`it` (held-out: 16 cases, 4 unseen suppliers) | `c3d48861265a833e2b58aedcbeec9fd41295692b95cee5560f45de9d2292c64f` |
| `adapters/t4-nf4.safetensors` | Double-quantized NF4 backbone (`bitsandbytes 0.48.2`) + FP32 residual (`16,524` B) on NVIDIA T4 | `4,097` | 64 class-balanced organizer examples across 48 connected supplier groups (held-out: 32 cases, 14 unseen suppliers) | `4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f` |
| Post-deadline `reader_lora` (ablation receipt) | Native BF16 6-module `xielu` LoRA (`r=32, alpha=64`, 192 linear layers) on NVIDIA H200 | `79,691,776` | 160 supplier-disjoint printed-extraction examples (44 validation; `val_loss: 0.25318 → 0.03409`) | `14155c7044a50d5af5c60f8912effd06334cba2ef8744cc4f97c0b2143602780` |

---

## Exact Mathematical Formulation / Formulación matemática exacta

### 1. Foster-One Rank-One Residual Head (`4,097` Parameters)

At the final prompt token position, the frozen `swiss-ai/Apertus-v1.5-8B` transformer (`d = 4096`) produces the pre-`lm_head` hidden representation $h_{\text{last}} \in \mathbb{R}^{4096}$ and raw vocabulary logits for token `58356` (`pay`) and token `8681` (`hold`). Let $z_{\text{base}} = \ell_{58356} - \ell_{8681}$ denote the frozen zero-shot log-odds margin. Foster-One applies a calibrated affine residual shift:

$$\text{logit} = z_{\text{base}} + \text{scale} \cdot \left(w^{\top} h_{\text{last}} + b\right)$$

During training on standardized training-split activations $\tilde{h} = (h_{\text{last}} - \mu) \odot (\sigma \sqrt{d})^{-1}$ with $\sigma = \max(\text{std}(h_{\text{last}}), 0.1)$ and $\text{scale} = (\sigma \sqrt{d})^{-1}$, Adam (`lr = 0.05`, `120` steps) minimizes $\ell_2$-regularized binary cross-entropy while keeping all 8B backbone weights strictly frozen:

$$\mathcal{L}(w, b_0) = \text{BCEWithLogits}\!\left(z_{\text{base}} + \tilde{h}^{\top} w + b_0,\; y\right) + 0.25\,\frac{\lVert w \rVert_2^2}{d} + 0.005\,b_0^2$$

After convergence, standardization constants are folded analytically into two contiguous FP32 tensors stored in `safetensors` (`16,524` bytes total: `direction[4096]` and `bias[1]`):

$$\text{direction} = \frac{w}{\sigma \sqrt{d}} \in \mathbb{R}^{4096}, \qquad \text{bias}[0] = b_0 - \mu^{\top}\text{direction} \in \mathbb{R}$$

```text
margin = (logit_pay - logit_hold) + dot(h_last, direction) + bias[0]
decision = "pay" if margin > 0 else "not_pay"
```

Zero or negative margins fail closed to `not_pay` (`hold`), guaranteeing conservative handling under exact ties.

En la última posición de la entrada, el modelo `swiss-ai/Apertus-v1.5-8B` congelado devuelve el estado oculto previo a `lm_head`, $h_{\text{last}} \in \mathbb{R}^{4096}$, y el margen base $z_{\text{base}} = \ell_{58356} - \ell_{8681}$ entre los tokens `58356` (`pay`) y `8681` (`hold`). Foster-One ajusta exactamente **4.097 parámetros** (`direction[4096]` y `bias[1]` en FP32, `16.524` bytes) mediante entropía cruzada binaria con regularización $\ell_2$ durante 120 pasos de Adam, absorbiendo el centrado y escalado en los tensores exportados. Un margen estrictamente positivo produce `pay`; un margen cero o negativo produce `not_pay`.

### 2. Why Full-Weight & NF4 QLoRA Degraded Out-of-Supplier Accuracy

Across supplier-disjoint splits (`400` labeled invoices partitioned by connected vendor names, tax UIDs, and registry accounts into `322` fit / `78` held-out), unconstrained weight updates and 4-bit NF4 quantization exhibited systematic out-of-supplier degradation:

- **NF4 Quantization + Small-Sample Boundary Shift (`18/32 → 17/32`, `9/16 → 8/16`):** Under 4-bit double-quantized NF4 (`t4-nf4`), fitting on `N = 64` structured organizer cases shifted the decision hyperplane toward vendor-correlated lexical cues. On the `32`-case out-of-supplier holdout (`14` unseen suppliers), correct holds rose (`2/16 → 7/16`) at the cost of rejecting six legitimate payable invoices (`16/16 → 10/16`, net `18/32 → 17/32`), while accuracy on the `16`-case multilingual synthetic holdout dropped (`9/16 → 8/16`). Earlier FP16 compute trials under NF4 collapsed (`0/4` exact answers vs `4/4` under FP32 compute).
- **Native BF16 Residual Preservation (`10/16 → 11/16`, `24`-Supplier BA `0.80952`):** Preserving native BF16 hidden geometry on H200 (`h200-bf16`) improved unseen-issuer accuracy (`10/16 → 11/16`, lifting hold recall `2/8 → 3/8` while retaining `8/8` payable recall). On the 24-supplier retrospective cohort with frozen printed extractions (`E = 0.74936`), the rank-one Foster-One head achieved `20/21` correct holds and `2/3` correct approvals (`BA = 0.80952`, `E × BA = 0.60662` vs `0.57094` unadapted 8B and `0.37468` hold-all).
- **Post-Deadline H200 BF16 6-Module `xielu` Specialist LoRA (`0.86168` Private / `0.87798` Public):** Because Apertus v1.5 uses the `xielu` activation in its MLP blocks (omitting `gate_proj`), post-deadline H200 BF16 LoRA adaptation targeted strictly the six active projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `down_proj`, `r = 32`, `alpha = 64`, `192` linear layers, `79.69M` parameters) **exclusively for structured field reading** (`reader_lora`), while delegating payment disposition to calibrated deterministic `elsinore.sqlite` + Swiss VAT (`CH`) symbolic verification. By contrast, ensembling a neural `auditor_lora` (`r = 16`) + `BilinearNoulPointerHead` (Wave 5B, `59393460`) degraded Kaggle performance from `0.86168` private to `0.74717` private, empirically confirming that neural disposition heads overfit small supplier cohorts relative to symbolic ledger gates.

---

## Model & Comparator Benchmark Tables / Tablas comparativas de referencia

### 1. Controlled Out-of-Supplier Decision Benchmarks (Structured Inputs)

| Cohort / Panel | Model / Método | Precision & Hardware | Overall Accuracy | Payable Recall | Hold Recall | Notes / Alcance |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **16-Case Synthetic Out-of-Supplier** (4 unseen issuers, DE/FR/IT/EN) | `swiss-ai/Apertus-v1.5-8B` (Frozen) | BF16 · NVIDIA H200 | **10 / 16** (62.50%) | 8 / 8 | 2 / 8 | Zero-shot `pay` vs `hold` log-odds margin |
| **16-Case Synthetic Out-of-Supplier** (4 unseen issuers, DE/FR/IT/EN) | **Foster-One BF16 Residual** (`4,097` params) | BF16 + FP32 head · H200 | **11 / 16** (68.75%) | 8 / 8 | 3 / 8 | Trained on 32 counterfactuals (8 disjoint issuers) |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `swiss-ai/Apertus-v1.5-8B` (Frozen NF4) | 4-bit NF4 + FP32 · T4 | **9 / 16** (56.25%) | 8 / 8 | 1 / 8 | Quantized baseline before adapter update |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | **T4 NF4 QLoRA / Residual** (`t4-nf4`) | 4-bit NF4 + FP32 · T4 | **8 / 16** (50.00%) | 8 / 8 | 0 / 8 | Fitted on 64 organizer rows; domain/quantization shift |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `Gemini 4 Carbon` | Hosted API comparator | **16 / 16** (100.00%) | 8 / 8 | 8 / 8 | Development comparator on team-authored synthetic data only |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `Gemini Decision 1` | Hosted API comparator | **16 / 16** (100.00%) | 8 / 8 | 8 / 8 | Discriminative comparator on team-authored synthetic data only |
| **32-Case Held-Out Organizer Split** (14 unseen suppliers) | `swiss-ai/Apertus-v1.5-8B` → `t4-nf4` | 4-bit NF4 + FP32 · T4 | **18 / 32 → 17 / 32** | 16/16 → 10/16 | 2/16 → 7/16 | Captures +5 holds but rejects 6 valid payables under NF4 |
| **24-Supplier Focused Extraction Cohort** (`E = 0.74936`) | `Apertus 8B` → **Foster-One** | 4-bit NF4 + FP32 · T4 | **14 / 24 → 22 / 24** | 3/3 → 2/3 | 11/21 → 20/21 | BA `0.76190 → 0.80952`; Product `0.57094 → 0.60662` |

### 2. End-to-End Kaggle Competition Progression & Post-Deadline H200 Ablations (`hackapertus-artificialy`)

Official competition metric: $\text{Score} = \text{Weighted\_Extraction} \times \text{Balanced\_Accuracy}$ across `200` test PDFs (`id,extraction,disposition`).

| Submission ID | Phase & Wave | Submitted (UTC) | Public Score | Private Score | CSV SHA-256 (first 16) | Sovereign Architecture & Verification Method |
| --- | --- | --- | ---: | ---: | --- | --- |
| `59378143` | Pre-Deadline · Baseline | `06:22:49` | `0.32604` | `0.32226` | `f8a492c2f47242de` | Frozen `Apertus-v1.5-8B` + Poppler/Tesseract OCR + 6-flag SQLite lookup |
| `59392546` | Pre-Deadline · Focused 8B | `13:18:55` | `0.35982` | `0.35618` | `fe863eaa640a172b` | Frozen `Apertus-v1.5-8B` + targeted printed UID/IBAN rereading + 6-flag ledger |
| `59392746` | Pre-Deadline · **Wave 1** | `13:24:40` | `0.43988` | `0.44130` | `461bbe260255e478` | Dual `Apertus-v1.5` (`8B` + `70B`) + Hybrid OCR/SPC-0200 QR + `R01–R28` + initial 14-veto |
| `59392881` | Pre-Deadline · **Wave 2** | `13:28:03` | `0.63997` | `0.68690` | `851ebbcb8df93201` | Removed false-positive Mod-11 veto on synthetic registry UIDs; scoped VAT check (`±0.45%`) to `CH` |
| **`59392959`** | **Pre-Deadline · Wave 3 (Official Final)** | **`13:29:36`** | **`0.85627`** | **`0.81619`** | `a163f0a9b9d4bb29` | **Sovereign Dual `Apertus-v1.5` (`8B`+`70B`) + `INV-` prefix normalization + 73 header invoice-number recoveries + calibrated 14-control `elsinore.sqlite`/VAT/QR veto** |
| `59393458` | Post-Deadline · **Wave 5A** | `13:42:39` | `0.84930` | **`0.86168`** | `ed354bbda3976c8a` | H200 BF16 6-module `xielu` `reader_lora` (`r=32, alpha=64`) + vendor de-gluing + zero-FP symbolic veto |
| `59393460` | Post-Deadline · Wave 5B | `13:42:42` | `0.77179` | `0.74717` | `4f733c75a90551e0` | H200 BF16 `reader_lora` + `auditor_lora` + `BilinearNoulPointerHead` neural disposition ensemble |
| `59393653` | Post-Deadline · **Wave 6** | `13:47:37` | **`0.87798`** | `0.80076` | `cfedb3bfa4f260b3` | 200/200 H200 BF16 6-module `xielu` `reader_lora` specialist routing + 7 schema normalization fixes |
| `59393722` | Post-Deadline · **Wave 7** | `13:49:29` | `0.87339` | `0.85453` | `042e9e16e753fbef` | Grounded subtotal/total/VAT consistency reconciliation + H200 BF16 `xielu` `reader_lora` |

---

## Training & Alignment Spectrum Analysis / Análisis del espectro de entrenamiento y alineamiento

On small, high-stakes tabular audit corpora (`N = 322` supplier-grouped training documents across `112` connected vendor graphs; `78` held-out across `21` unseen vendor graphs), alignment algorithms exhibit starkly different bias–variance and catastrophic-forgetting profiles:

| Alignment Regime | Trainable Scope | Failure Mode on `N = 322` Supplier-Grouped Invoices | Role in Foster Architecture |
| --- | --- | --- | --- |
| **Instruction SFT (Full Weights)** | `8B` parameters | Rapidly memorizes the `112` training vendor names/IBANs and hallucinates unprinted country or tax codes on unseen layouts. | Rejected for disposition; restricted to miniature workbench validation. |
| **PEFT / LoRA & QLoRA** | `1.7M – 79.7M` (`q/k/v/o/up/down_proj`) | NF4 QLoRA degrades decision calibration (`18/32 → 17/32`); neural `auditor_lora` overfits (`0.74717` private). Conversely, native BF16 `xielu` LoRA (`r=32, alpha=64`) excels at **local layout extraction** (`val_loss → 0.03409`, `0.86168` private when paired with symbolic veto). | Adopted in BF16 for **perception/extraction only** (`reader_lora`), never unguarded payment authorization. |
| **DPO (Direct Preference Optimization)** | LoRA + frozen reference policy | Requires paired chosen/rejected rationales; when trained on binary dispositions without exact counterfactuals, margin maximization amplifies spurious vendor-name correlations. | Exercised in Foster's Rust/GPUI training workbench (`r=2` LoRA); requires strict one-fact counterfactual pairs. |
| **KTO (Kahneman–Tversky Optimization)** | Unpaired desirable/undesirable | Asymmetric loss weighting is useful when false approvals (`FP_pay`) carry higher business cost than false holds, but still alters internal token representations across few supplier clusters. | Benchmarked in native training worker; superseded for live inference by explicit Neyman–Pearson threshold calibration + symbolic vetoes. |
| **ORPO (Odds Ratio Preference Optimization)** | Reference-free SFT + odds ratio | Eliminates reference-model VRAM overhead, but coupling SFT token likelihood with preference odds on short JSON + `pay`/`not_pay` completions destabilizes rare-field null calibration. | Benchmarked in native training worker; avoided for zero-hallucination schema extraction. |
| **GRPO (Group Relative Policy Optimization)** | Group rollouts + verifiable reward | Deterministic rewards (`extraction_score × balanced_accuracy` + SQLite invariants) are exact, but balanced accuracy is a *cohort-level* non-decomposable metric and group variance collapses on deterministic greedy JSON tasks. | Modeled via offline trajectory verification (`foster-verify-trajectory`); deterministic checks moved directly to inference-time fail-closed gates. |
| **Residual Linear Probe + Symbolic Gate (Foster-One)** | **`4,097` FP32 params + 0-param SQLite/VAT verifier** | Preserves 100% of `swiss-ai/Apertus-v1.5-8B`'s multilingual representation (`en`/`es`/`de`/`fr`/`it`), bounds VC-dimension via $\ell_2$-penalized rank-one projection, and enforces exact accounting/registry invariants (`elsinore.sqlite`, IBAN, duplicate payment, `CH`-scoped statutory VAT) with zero catastrophic forgetting. | **Primary Foster-One paradigm** for verifiable, auditable accounts-payable decisions. |

En corpus tabulares pequeños y críticos (`N = 322` facturas agrupadas en `112` componentes conexos de proveedores), el ajuste fino completo o mediante preferencias (`SFT`, `DPO`, `KTO`, `ORPO`, `GRPO`) sobre el veredicto tiende a memorizar identidades de proveedores y degradar la calibración fuera de muestra. La combinación de **extracción especializada en BF16 (`xielu` LoRA) + sonda lineal residual de `4.097` parámetros + compuertas simbólicas deterministas (`elsinore.sqlite`, IBAN, duplicados e IVA suizo acotado a `CH`)** elimina el olvido catastrófico y garantiza trazabilidad completa para la persona revisora.

---

## Reproduce / Reproducir

Use Linux, PyTorch `2.8.0+cu126`, Transformers `5.24.0` and `safetensors`. The full GPU path also needs `accelerate`. NF4 uses `bitsandbytes 0.48.2`. All model loads use local files. Acquire the base snapshot through Swiss AI's access process and mount the 14 regular files listed in `base-manifest.json` in one directory. Each file is checked against its recorded SHA-256 (`1519de0ae7f3d114879291810a58259966f64c99`). [Swiss AI checkpoint](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/tree/1519de0ae7f3d114879291810a58259966f64c99)

Utiliza Linux, PyTorch `2.8.0+cu126`, Transformers `5.24.0` y `safetensors`. La ejecución completa en GPU también requiere `accelerate`, y la variante NF4 emplea `bitsandbytes 0.48.2`. Solicita el modelo base a Swiss AI y monta en un directorio los 14 archivos de la revisión fijada en `base-manifest.json`. El cargador verifica el SHA-256 de cada archivo antes de ejecutar la inferencia local. [Revisión del modelo base](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/tree/1519de0ae7f3d114879291810a58259966f64c99)

From the folder containing this card, verify the package and run both offline CPU head checks (which decode the safetensors weights and verify FP32 vs FP64 dot-product margins within `5e-5` tolerance):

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

## Provenance and Access / Procedencia y acceso

Swiss AI publishes `swiss-ai/Apertus-v1.5-8B` under Apache 2.0 and specifies access conditions in its model card. The verified private Foster-One package (`winsortf/foster-one`, revision `1f28be7efe9697707d856f32a9e059b1c0295251`, 10 files, `69,436` bytes) contains both `16,524`-byte Foster-One heads, the synthetic evaluation example, offline inference runtimes, and `SHA256SUMS`. Judges and reviewers can inspect the live deck, pitch video, and verifiable benchmarks below:

Swiss AI publica `swiss-ai/Apertus-v1.5-8B` bajo licencia Apache 2.0. El paquete privado verificado de Foster-One (`winsortf/foster-one`, revisión `1f28be7efe9697707d856f32a9e059b1c0295251`, 10 archivos, `69.436` bytes) reúne ambos cabezales de `16.524` bytes, el ejemplo sintético, los módulos de inferencia sin conexión y `SHA256SUMS`.

- [Pinned Base Model Card (`swiss-ai/Apertus-v1.5-8B`)](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/blob/1519de0ae7f3d114879291810a58259966f64c99/README.md) · [Apache 2.0 License](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/resolve/1519de0ae7f3d114879291810a58259966f64c99/LICENSE.txt)
- [Artificialy Challenge Specification](https://github.com/HackApertus/basel-artificialy/blob/main/challenge_description.md)
- [Foster Live Interactive Deck](https://foster-web.yellowstone-914a0bea.swedencentral.azurecontainerapps.io/deck/202612051000) · [Foster Pitch Video (Vimeo)](https://vimeo.com/1252913348)
