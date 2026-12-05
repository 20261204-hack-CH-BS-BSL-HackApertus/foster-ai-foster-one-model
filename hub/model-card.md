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

**Foster-One** uses a trained residual head on frozen **`swiss-ai/Apertus-v1.5-8B`** (revision `1519de0ae7f3d114879291810a58259966f64c99`) to predict `pay` or `not_pay` from structured printed invoice evidence and company-ledger checks (`elsinore.sqlite`). The T4 and H200 heads below were fitted on different corpora. Their benchmark outcomes concern invoice recommendations. Live payment authorization and accuracy across all five workspace languages were outside these evaluations.

**Foster-One** utiliza un cabezal residual entrenado sobre **`swiss-ai/Apertus-v1.5-8B`** congelado (revisión `1519de0ae7f3d114879291810a58259966f64c99`) para predecir `pay` o `not_pay` a partir de la evidencia impresa de la factura y de comprobaciones del registro contable (`elsinore.sqlite`). Los cabezales de T4 y H200 se ajustaron con corpus distintos. Las evaluaciones midieron recomendaciones sobre facturas. La autorización de pagos reales y la exactitud en los cinco idiomas del entorno quedaron fuera de su alcance.

## Released Artifacts / Artefactos publicados

| File / Archivo | Precision & Hardware / Perfil y hardware | Trainable Parameters / Parámetros | Fit Corpus / Datos de ajuste | SHA-256 |
| --- | --- | ---: | --- | --- |
| `adapters/h200-bf16.safetensors` | Native BF16 backbone + FP32 residual (`16,524` B) on NVIDIA H200 | `4,097` | 32 team-authored counterfactual cases across 8 suppliers in `de`/`en`/`fr`/`it` (held-out: 16 cases, 4 unseen suppliers) | `c3d48861265a833e2b58aedcbeec9fd41295692b95cee5560f45de9d2292c64f` |
| `adapters/t4-nf4.safetensors` | Double-quantized NF4 backbone (`bitsandbytes 0.48.2`) + FP32 residual (`16,524` B) on NVIDIA T4 | `4,097` | 64 class-balanced organizer examples across 48 connected supplier groups (held-out: 32 cases, 14 unseen suppliers) | `4f0034171203ac9eee497b414473ac1ae2af77d9fb94eb4a50713474e918601f` |
| Separate specialist `reader_lora` (reported in post-deadline submissions) | Native BF16 six-module `xielu` LoRA (`r=32, alpha=64`, 192 linear layers) on NVIDIA H200 | `79,691,776` | 160 printed-extraction examples for fitting, 44 for validation (`val_loss: 0.25318 → 0.03409`) | `14155c7044a50d5af5c60f8912effd06334cba2ef8744cc4f97c0b2143602780` |

---

## Exact Mathematical Formulation / Formulación matemática exacta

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

En la última posición de la entrada, el modelo `swiss-ai/Apertus-v1.5-8B` congelado devuelve el estado oculto previo a `lm_head`, $h_{\text{last}} \in \mathbb{R}^{4096}$, y el margen base $z_{\text{base}} = \ell_{58356} - \ell_{8681}$ entre los tokens `58356` (`pay`) y `8681` (`hold`). Foster-One ajusta exactamente **4.097 parámetros** (`direction[4096]` y `bias[1]` en FP32, `16.524` bytes) mediante entropía cruzada binaria con regularización $\ell_2$ durante 120 pasos de Adam, absorbiendo el centrado y escalado en los tensores exportados. Un margen estrictamente positivo produce `pay`; un margen cero o negativo produce `not_pay`.

### 2. Measured limits of the two residual heads and the separate H200 LoRA

The organizer corpus contained 322 fitting invoices and 78 held out by supplier group. The T4 residual head used a 64/32 subset. The H200 residual head used fictional invoices. Each experiment compared its head with the unadapted model on the same frozen backbone and the same prompts. Training corpus and backbone precision both varied between runs, so this comparison cannot isolate the effect of precision.

- **T4, NF4 backbone and FP32 residual.** The head fitted 64 organizer examples from 48 supplier groups. On 32 examples from 14 other groups, correct holds rose from `2/16` to `7/16` and correct approvals fell from `16/16` to `10/16` (`18/32 → 17/32` overall). On the 16 fictional controls, the raw model scored `9/16` and the head scored `8/16`, approving all eight cases that required a hold. These measurements compare raw and adapted decisions from the same forward passes. [T4 training and evaluation receipt](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/7bf05fcca3031bf6684d0635713b548b8b02efe3781d91a5a326d114441eee74/evidence/organizer-t4/receipt.json)
- **H200, BF16 backbone and separate FP32 residual.** This head fitted 32 fictional cases from eight suppliers. On 16 cases from four other fictional suppliers, it scored `11/16` against `10/16` for its raw BF16 baseline. Both approved `8/8` payables. Correct holds rose from `2/8` to `3/8`, leaving five false approvals. [H200 residual receipt](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/7bf05fcca3031bf6684d0635713b548b8b02efe3781d91a5a326d114441eee74/brev/bf16-adapter-receipt.json)
- **Historical organizer panel, T4 head.** A later comparison held extraction fixed (`E = 0.74936`) on 24 previously opened invoices from 24 suppliers. The T4 head correctly approved `2/3` payables and correctly held `20/21`, making one false approval and one false hold. Balanced accuracy was `0.80952` for the head and `0.76190` for raw NF4. The corresponding products were `0.60662` and `0.57094`, versus `0.37468` for all-hold. The separate 208-case trained-head entry closed before execution. The 37-case prospective comparison also closed without a score. [Paired counts](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/434a0dbd01e95f697d91a53ba8d732090b43b6b1a5ed3f124ac28ec62aa0e499/ops/focused_head_probe/results.json) · [Run status](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-ai-foster-one-model/blob/434a0dbd01e95f697d91a53ba8d732090b43b6b1a5ed3f124ac28ec62aa0e499/ops/focused_head_probe/results.md)
- **H200 reader LoRA, a separate specialist.** The operator reported a BF16 `reader_lora` with `r=32`, `alpha=64` across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj` and `down_proj` (192 linear layers). In the post-deadline practice history, Wave 5A scored **0.84930 public / 0.86168 private**, Wave 5B scored **0.77179 / 0.74717**, and Wave 6 scored **0.87798 / 0.80076**. The operator attributed 5A to the reader, vendor-name repair and symbolic checks, 5B to a reader–auditor ensemble with a separate bilinear head, and 6 to specialist routing and field normalization. Each score belongs to a complete submission. The differences do not identify a reader effect, an overfitting mechanism or either released 4,097-weight head. [Submission scores and attribution](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry/blob/832cf0c23cb8c740f61dbb1378ce1a3a5a87519d2b649c205d5e574f3932dc06/ops/kaggle/wave-attribution-corroboration-20261205.json) · [Team method receipt](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry/blob/7b7f44be4207a3ab498d15913a86799572046526253cdd77ca872700851a9156/ops/kaggle/kaggle-wave-receipt-20261205.json)

---

## Model & Comparator Benchmark Tables / Tablas comparativas de referencia

### 1. Structured-input decision benchmarks

| Cohort / Panel | Model / Método | Precision & Hardware | Overall Accuracy | Payable Recall | Hold Recall | Notes / Alcance |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **16-Case Synthetic Out-of-Supplier** (4 unseen issuers, DE/FR/IT/EN) | `swiss-ai/Apertus-v1.5-8B` (Frozen) | BF16 · NVIDIA H200 | **10 / 16** (62.50%) | 8 / 8 | 2 / 8 | Zero-shot `pay` vs `hold` log-odds margin |
| **16-Case Synthetic Out-of-Supplier** (4 unseen issuers, DE/FR/IT/EN) | **Foster-One BF16 Residual** (`4,097` params) | BF16 + FP32 head · H200 | **11 / 16** (68.75%) | 8 / 8 | 3 / 8 | Trained on 32 counterfactuals (8 disjoint issuers) |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `swiss-ai/Apertus-v1.5-8B` (Frozen NF4) | 4-bit NF4 + FP32 · T4 | **9 / 16** (56.25%) | 8 / 8 | 1 / 8 | Quantized baseline before adapter update |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | **Foster-One T4 residual** (`t4-nf4`, 4,097 FP32 parameters) | 4-bit NF4 + FP32 · T4 | **8 / 16** (50.00%) | 8 / 8 | 0 / 8 | Fitted on 64 organizer examples. Approved all 16 fictional cases. |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `Gemini 4 Carbon` | Hosted API comparator | **16 / 16** (100.00%) | 8 / 8 | 8 / 8 | Development comparator on team-authored synthetic data only |
| **16-Case Synthetic Out-of-Supplier** (same 16 prompts) | `Gemini Decision 1` | Hosted API comparator | **16 / 16** (100.00%) | 8 / 8 | 8 / 8 | Discriminative comparator on team-authored synthetic data only |
| **32-Case Held-Out Organizer Split** (14 unseen suppliers) | `swiss-ai/Apertus-v1.5-8B` → `t4-nf4` | 4-bit NF4 + FP32 · T4 | **18 / 32 → 17 / 32** | 16/16 → 10/16 | 2/16 → 7/16 | Captures +5 holds but rejects 6 valid payables under NF4 |
| **Historical focused extraction panel** (24 previously opened invoices from 24 suppliers, `E = 0.74936`) | Raw NF4 `Apertus 8B` → **Foster-One T4 residual** | 4-bit NF4 + FP32 · T4 | **14 / 24 → 22 / 24** | 3/3 → 2/3 | 11/21 → 20/21 | BA `0.76190 → 0.80952`. Product `0.57094 → 0.60662`. |

### 2. Official Kaggle entries and post-deadline practice (`hackapertus-artificialy`)

Kaggle records each complete submission’s acceptance time, public score and private score. The metric multiplies weighted extraction by balanced decision accuracy. The table covers the first nine submissions through Wave 7. The team supplied the recipes and CSV digests. A separate check verified the retained files’ hashes. Per-invoice model use and hidden-field correctness are unavailable from the leaderboard. [Authenticated score records](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry/blob/832cf0c23cb8c740f61dbb1378ce1a3a5a87519d2b649c205d5e574f3932dc06/ops/kaggle/wave-attribution-corroboration-20261205.json) · [Archived-file verification](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/foster-artificialy-entry/blob/9192859e81d4dd4e86ec348a6cb6c8916720f99942a680e36ec0c156190ca2a3/ops/kaggle/wave-artifact-checks-20261205.json)

| Submission ID | Phase & Wave | Submitted (UTC) | Public Score | Private Score | Archived CSV SHA-256 (first 16) | Team-reported recipe |
| --- | --- | --- | ---: | ---: | --- | --- |
| `59378143` | Pre-Deadline · Baseline | `06:22:49` | `0.32604` | `0.32226` | `f8a492c2f47242de` | Frozen `Apertus-v1.5-8B` + Poppler/Tesseract OCR + 6-flag SQLite lookup |
| `59392546` | Pre-Deadline · Focused 8B | `13:18:55` | `0.35982` | `0.35618` | `fe863eaa640a172b` | Frozen `Apertus-v1.5-8B` + targeted printed UID/IBAN rereading + 6-flag ledger |
| `59392746` | Pre-Deadline · **Wave 1** | `13:24:40` | `0.43988` | `0.44130` | `461bbe260255e478` | Apertus 8B with optional 70B review, hybrid OCR/SPC-0200 QR, `R01–R28` repairs and 14 checks |
| `59392881` | Pre-Deadline · **Wave 2** | `13:28:03` | `0.63997` | `0.68690` | `851ebbcb8df93201` | Removed false-positive Mod-11 veto on synthetic registry UIDs; scoped VAT check (`±0.45%`) to `CH` |
| **`59392959`** | **Pre-Deadline · Wave 3 (Official Final)** | **`13:29:36`** | **`0.85627`** | **`0.81619`** | `a163f0a9b9d4bb29` | Apertus 8B with optional 70B review, `INV-` prefix normalization, 14 ledger/VAT/QR checks and **73 previously missing invoice-number fields reportedly filled**. The fill count and individual fills’ correctness were not independently verified. |
| `59393458` | Post-Deadline · **Wave 5A** | `13:42:39` | `0.84930` | **`0.86168`** | `ed354bbda3976c8a` | H200 BF16 six-module `reader_lora`, supplier-name token repair and a symbolic veto. Hidden-test false approvals were not reported. |
| `59393460` | Post-Deadline · Wave 5B | `13:42:42` | `0.77179` | `0.74717` | `4f733c75a90551e0` | H200 BF16 `reader_lora` + `auditor_lora` + `BilinearNoulPointerHead` neural disposition ensemble |
| `59393653` | Post-Deadline · **Wave 6** | `13:47:37` | **`0.87798`** | `0.80076` | `cfedb3bfa4f260b3` | Operator reports H200 BF16 `reader_lora` routing on 200 invoices and seven field-normalization changes. |
| `59393722` | Post-Deadline · **Wave 7** | `13:49:29` | `0.87339` | `0.85453` | `042e9e16e753fbef` | Grounded subtotal/total/VAT consistency reconciliation + H200 BF16 `xielu` `reader_lora` |

---

## Training & Alignment Spectrum Analysis / Análisis del espectro de entrenamiento y alineamiento

The organizer corpus has 322 fitting invoices from 112 supplier groups and 78 held-out invoices from 21 groups. It provides context for the design choices below. The recorded head and specialist runs used the smaller training sets identified above. Only the cited experiments report measured invoice outcomes.

| Alignment Regime | Trainable Scope | Measured outcomes or design considerations | Role in Foster Architecture |
| --- | --- | --- | --- |
| **Instruction SFT (Full Weights)** | `8B` parameters | Full-weight updates on a small supplier corpus could learn vendor identifiers or layouts. The reported invoice experiments did not measure this effect. | Workbench option. The measured disposition runs froze the backbone. |
| **PEFT / LoRA & QLoRA** | Configuration-dependent. The H200 reader trained `79,691,776` parameters. | Its validation loss fell from `0.25318` to `0.03409` on 44 examples. Kaggle scored the complete reader-based practice submissions. The distinct T4 `18/32 → 17/32` comparison measured an FP32 residual on an unchanged NF4 backbone. | The operator describes the reader as an extraction specialist and the separate reader–auditor ensemble as a practice variant. |
| **DPO (Direct Preference Optimization)** | LoRA + frozen reference policy | Chosen/rejected pairs can express a formatting preference. Pairs that lack a verified reason for a hold could reward incidental wording. | Exercised in Foster’s Rust/GPUI workbench (`r=2` LoRA). Invoice generalization was not measured here. |
| **KTO (Kahneman–Tversky Optimization)** | Unpaired desirable/undesirable judgments | Asymmetric weighting can express a higher cost for a false approval. A held-out invoice comparison would be needed to quantify that effect. | Workbench training option. |
| **ORPO (Odds Ratio Preference Optimization)** | Reference-free SFT + odds ratio | The objective avoids reference-model memory. Its effect on missing-field calibration in this corpus remains unmeasured. | Workbench training option. |
| **GRPO (Group Relative Policy Optimization)** | Group rollouts + verifiable reward | Schema and arithmetic checks can supply rewards. Balanced accuracy requires invoices from both decision classes. | Offline trajectory verification is a separate use of deterministic checks. |
| **Residual Linear Probe (Foster-One)** | **4,097 FP32 parameters** on a frozen 8B backbone | The backbone weights remained unchanged. The two heads made false approvals on fictional or historical panels. The experiments measured decision accuracy on those panels and did not establish five-language robustness or safety for live payments. | Lightweight decision benchmark. The operator receipts for official Wave 3 and practice Wave 5A do not identify either released head. |

En los ejemplos del organizador reservados durante el entrenamiento, Apertus NF4 en T4 acertó `18/32` y su cabezal residual FP32 acertó `17/32`. En 24 facturas ya examinadas, ese mismo cabezal obtuvo una exactitud equilibrada de `0,80952`, con una aprobación indebida y una retención indebida. En los casos ficticios de H200, el modelo base BF16 acertó `10/16` y el otro cabezal, también ajustado con casos ficticios, acertó `11/16` y aprobó por error cinco de las ocho facturas que debían retenerse. En Kaggle, la Wave 3 oficial obtuvo `0,85627` en la partición pública y `0,81619` en la privada. Entre los envíos de práctica posteriores al cierre, la Wave 5A obtuvo `0,84930 / 0,86168`, la 5B `0,77179 / 0,74717` y la 6 `0,87798 / 0,80076`. El operador describió los componentes de cada envío. Las puntuaciones corresponden a los archivos completos y no permiten atribuir la diferencia a un adaptador concreto. [Síntesis y fuentes en español](https://github.com/20261204-hack-CH-BS-BSL-HackApertus/project-knowledge-graph/blob/a18c179ad41f2de8f19b7e305d340e05003b0a1f67591148c0558d3c05b98785/deepsearch/overfitting-data-synthesis/overfitting-data-synthesis-es.md)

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
