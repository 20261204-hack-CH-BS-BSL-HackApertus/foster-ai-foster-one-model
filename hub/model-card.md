---
base_model: swiss-ai/Apertus-v1.5-8B
base_model_relation: adapter
language:
  - en
  - de
  - fr
  - it
tags:
  - invoice-processing
  - safetensors
  - structured-data
---

# Foster-One · Invoice decisions / Decisiones sobre facturas

**Foster-One** takes printed fields and company register evidence as text and returns `pay` or `not_pay`. A reviewer can compare its decision with the source document. Each released adapter adjusts one frozen Apertus output margin. Use the matching numerical profile for each file.

**Foster-One** recibe los campos impresos y los datos del registro de la empresa en forma de texto y devuelve `pay` o `not_pay`. La persona revisora puede contrastar la decisión con la factura. Cada adaptador ajusta el margen de salida de un modelo Apertus congelado. Utiliza el perfil numérico correspondiente a cada archivo.

| File / Archivo | Backbone / Modelo base | Fit / Entrenamiento |
| --- | --- | --- |
| `adapters/h200-bf16.safetensors` | BF16 on NVIDIA H200 | 32 team-authored fictional examples from 8 suppliers, in DE/EN/FR/IT. / 32 ejemplos ficticios creados por el equipo, de 8 proveedores, en DE/EN/FR/IT. |
| `adapters/t4-nf4.safetensors` | Double-quantized NF4 with FP32 compute on NVIDIA T4 | 64 structured organizer examples from 48 suppliers, with English prompts. / 64 ejemplos estructurados del organizador, de 48 proveedores, con instrucciones en inglés. |

## Calculation / Cálculo

At the final prompt position, the text model returns the input to its output head, `h`, and logits for token 58356 (`pay`) and token 8681 (`hold`). Each safetensors file is 16,524 bytes and contains an FP32 vector `direction[4096]` and an FP32 scalar stored as `bias[1]`. The update has 4,097 fitted parameters. Adam optimized binary cross-entropy with penalties for 120 steps. The base weights stayed frozen. A strictly positive margin returns `pay`. Zero or a negative margin returns `not_pay`.

En la última posición de la entrada, el modelo devuelve el vector que recibe su capa de salida, `h`, y los logits de los tokens 58356 (`pay`) y 8681 (`hold`). Cada archivo safetensors ocupa 16.524 bytes y contiene el vector FP32 `direction[4096]` y el término independiente FP32 `bias[1]`. Adam ajustó los 4.097 parámetros en 120 pasos mediante entropía cruzada binaria con penalizaciones. Los pesos de Apertus permanecieron congelados. Un margen positivo produce `pay`. Un margen nulo o negativo produce `not_pay`.

```text
margin = (logit_pay - logit_hold) + dot(h, direction) + bias[0]
```

## Reproduce / Reproducir

Use Linux, PyTorch 2.8.0+cu126, Transformers 5.24.0 and safetensors. The full GPU path also needs Accelerate. NF4 uses bitsandbytes 0.48.2. All model loads use local files. Acquire the base snapshot through Swiss AI's access process and mount the 14 regular files listed in `base-manifest.json` in one directory. Each file is checked against its recorded SHA-256. The base revision is `1519de0ae7f3d114879291810a58259966f64c99`. [Swiss AI checkpoint](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/tree/1519de0ae7f3d114879291810a58259966f64c99)

Utiliza Linux, PyTorch 2.8.0+cu126, Transformers 5.24.0 y safetensors. La ejecución completa en GPU también requiere Accelerate. La variante NF4 utiliza bitsandbytes 0.48.2. Solicita el modelo base a Swiss AI y monta en un directorio los 14 archivos normales de la revisión indicada en `base-manifest.json`. El programa carga los archivos locales tras comprobar su SHA-256. [Revisión del modelo base](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/tree/1519de0ae7f3d114879291810a58259966f64c99)

From the folder containing this card, verify the package and run both CPU head checks. These checks decode the weights and compare their arithmetic on a fixed synthetic hidden vector with an independent reference. / Desde la carpeta de esta ficha, comprueba los archivos y ejecuta ambas pruebas en CPU. Las pruebas leen los pesos y comparan el cálculo sobre un vector sintético fijo con una referencia independiente.

```sh
sha256sum -c SHA256SUMS
python3 predict.py --variant h200-bf16 --cpu-smoke
python3 predict.py --variant t4-nf4 --cpu-smoke
```

For a full text prediction, set `SNAPSHOT` to the mounted base and select the profile for your GPU. The two commands below are for separate environments. Both historical training runtimes predicted `pay` on this held-out, team-authored invoice. / Para obtener una decisión a partir del texto, indica en `SNAPSHOT` el directorio del modelo base. Cada comando corresponde a un entorno de GPU distinto. Ambas ejecuciones históricas predijeron `pay` para esta factura ficticia de evaluación creada por el equipo.

```sh
python3 predict.py --variant h200-bf16 --snapshot "$SNAPSHOT" < examples/invoice.txt
python3 predict.py --variant t4-nf4 --snapshot "$SNAPSHOT" < examples/invoice.txt
```

## Measured decisions / Decisiones observadas

| Inputs / Entradas | Frozen / Base | Foster-One | Correct holds / Retenciones correctas | Correct approvals / Pagos correctos |
| --- | ---: | ---: | --- | --- |
| H200, 16 fictional cases, 4 held-out suppliers / 16 casos ficticios, 4 proveedores reservados | 10/16 | 11/16 | 2/8 → 3/8 | 8/8 → 8/8 |
| T4, same 16 fictional cases / los mismos 16 casos ficticios | 9/16 | 8/16 | 1/8 → 0/8 | 8/8 → 8/8 |
| T4, 32 organizer cases, 14 held-out suppliers / 32 casos del organizador, 14 proveedores reservados | 18/32 | 17/32 | 2/16 → 7/16 | 16/16 → 10/16 |

Each row compares the fitted head with its frozen base on identical structured inputs. The T4 adapter held five more invoices correctly and rejected six more legitimate payments on the organizer holdout. These inputs already supplied invoice fields and register evidence. Document reading, payment execution, official Kaggle scoring and private leaderboard rank require separate evidence.

Cada fila compara el adaptador con su modelo base sobre las mismas entradas estructuradas. En la evaluación del organizador, el adaptador T4 retuvo correctamente cinco facturas más y bloqueó seis pagos legítimos más. Las entradas ya incluían los campos de la factura y la información del registro. La lectura de documentos, la ejecución de pagos, la puntuación oficial de Kaggle y la clasificación privada se evalúan por separado.

## Provenance and access / Procedencia y acceso

Swiss AI publishes the base under Apache 2.0 and specifies access conditions in its model card. This private handoff contains the two Foster heads, the example above, the local inference code and the checksums. The team has not designated a redistribution license for these heads. The Artificialy challenge describes its invoice data and scoring. The included example was authored separately by Foster. [Pinned base card](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/blob/1519de0ae7f3d114879291810a58259966f64c99/README.md) · [Base license](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/resolve/1519de0ae7f3d114879291810a58259966f64c99/LICENSE.txt) · [Artificialy challenge](https://github.com/HackApertus/basel-artificialy/blob/main/challenge_description.md)

Swiss AI publica el modelo base con licencia Apache 2.0 y detalla las condiciones de acceso en su ficha. Esta entrega privada contiene los dos adaptadores de Foster, el ejemplo anterior, el código de inferencia local y las sumas de comprobación. El equipo tiene pendiente definir la licencia de redistribución de los adaptadores. La descripción del reto de Artificialy recoge el origen de sus datos y el método de puntuación. El equipo creó la factura de ejemplo de forma independiente. [Ficha del modelo base](https://huggingface.co/swiss-ai/Apertus-v1.5-8B/blob/1519de0ae7f3d114879291810a58259966f64c99/README.md) · [Reto de Artificialy](https://github.com/HackApertus/basel-artificialy/blob/main/challenge_description.md)
