# Foster-One disposition results · Resultados de decisión de Foster-One

## English

The released Foster-One head correctly approved **two of three payable invoices** and correctly held **20 of 21 invoices requiring a hold** in the 24-supplier cohort. It made one false approval and one false hold. The raw Apertus decision approved all three payables and incorrectly approved ten invoices. On the eight corrected controls, Foster-One correctly approved two of four payables, with one false approval and two false holds.

The 24-supplier comparison met all three registered competition criteria. Against holding every invoice, the gain in weighted extraction × balanced accuracy was **167/720 (+0.23194444)**, above the 0.025 threshold. Excluding each supplier in turn left a positive balanced-accuracy gain in **24 of 24** comparisons, ranging from **19/84** to **10/21**. The study had only three payables in this cohort. Both cohorts and their class counts had been examined previously. The scorer recorded no verified supplier count for the eight corrected controls. [Registered design](registration.json)

These are descriptive competition forecasts on previously observed cases. The 32-case result qualified a separate 208-case private forecast covering 200 competition cases and eight controls. At the scoring cutoff below, its result and any corresponding official Kaggle score were pending. This experiment evaluated no live payment operations and grants no payment authorization.

## Español

En las 24 facturas de 24 proveedores, el clasificador Foster-One aprobó correctamente **dos de las tres facturas pagaderas** y retuvo **20 de las 21 que debían retenerse**. Aprobó una factura por error y retuvo otra que debía pagarse. El modelo Apertus sin adaptador aprobó las tres facturas pagaderas y también diez que debían retenerse. En los ocho controles corregidos, Foster-One aprobó dos de las cuatro facturas pagaderas, con una aprobación indebida y dos retenciones indebidas.

El grupo de 24 proveedores cumplió los tres criterios registrados para el concurso. Frente a retener todas las facturas, el producto de la extracción ponderada por la exactitud equilibrada aumentó **167/720 (+0,23194444)**, por encima del umbral de 0,025. Al excluir a cada proveedor por turno, la mejora de la exactitud equilibrada siguió siendo positiva en **24 de 24** comparaciones, con un mínimo de **19/84** y un máximo de **10/21**. Este grupo contenía solo tres facturas pagaderas. Ambos grupos y sus recuentos por clase ya se habían examinado. En los ocho controles corregidos, el evaluador dejó sin determinar el número de proveedores. [Diseño registrado](registration.json)

Estas cifras describen predicciones del concurso en casos ya observados. El resultado de los 32 casos cumplió el criterio para ejecutar por separado una previsión privada sobre 200 facturas del concurso y ocho controles. Al cierre de la evaluación indicado abajo, su resultado y cualquier puntuación oficial de Kaggle seguían pendientes. El estudio no evaluó la ejecución de pagos reales ni autoriza pagos.

## Confusion matrices and scores · Matrices de confusión y puntuaciones

The three methods share the same printed extraction within each cohort. Balanced accuracy (BA) is the mean of recall for payables and recall for holds. E is weighted extraction, fixed at **53/80** for the eight controls and **1169/1560** for the 24 suppliers. The final column gives their product.

Los tres métodos usan la misma extracción impresa en cada grupo. La exactitud equilibrada (BA) es la media de las proporciones de acierto en las facturas pagaderas y en las que deben retenerse. La extracción ponderada (E) se mantiene fija en **53/80** para los ocho controles y **1169/1560** para los 24 proveedores. La última columna muestra el producto de ambas medidas.

| Cases / Casos | Method / Método | Correct approvals / Aprobaciones correctas | False holds / Retenciones indebidas | False approvals / Aprobaciones indebidas | Correct holds / Retenciones correctas | BA | E × BA |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 | Foster-One | 2 | 2 | 1 | 3 | 5/8 | 53/128 |
| 8 | Raw Apertus / Apertus sin adaptador | 3 | 1 | 3 | 1 | 1/2 | 53/160 |
| 8 | Hold all / Retener todas | 0 | 4 | 0 | 4 | 1/2 | 53/160 |
| 24 | Foster-One | 2 | 1 | 1 | 20 | 17/21 | 2839/4680 |
| 24 | Raw Apertus / Apertus sin adaptador | 3 | 0 | 10 | 11 | 16/21 | 334/585 |
| 24 | Hold all / Retener todas | 0 | 3 | 0 | 21 | 1/2 | 1169/3120 |

## Paired differences · Diferencias emparejadas

For each row, positive values favour the first method. On the 24 cases, Foster-One removed nine false approvals made by raw Apertus and introduced one false hold. On the eight controls it removed two false approvals and introduced one false hold.

Los valores positivos favorecen al primer método de cada fila. En los 24 casos, Foster-One evitó nueve aprobaciones indebidas de Apertus sin adaptador e introdujo una retención indebida. En los ocho controles evitó dos aprobaciones indebidas e introdujo una retención indebida.

| Cases / Casos | First method − comparator / Primer método − referencia | Δ BA | Δ (E × BA) |
|---|---|---:|---:|
| 8 | Foster-One − hold all / retener todas | +1/8 | +53/640 |
| 8 | Foster-One − raw Apertus / Apertus sin adaptador | +1/8 | +53/640 |
| 8 | Raw Apertus / Apertus sin adaptador − hold all / retener todas | 0 | 0 |
| 24 | Foster-One − hold all / retener todas | +13/42 | +167/720 |
| 24 | Foster-One − raw Apertus / Apertus sin adaptador | +1/21 | +167/4680 |
| 24 | Raw Apertus / Apertus sin adaptador − hold all / retener todas | +11/42 | +1837/9360 |

## Execution record · Registro de ejecución

On December 5, 2026, the private T4 job ran from **12:30:25 to 12:35:20 UTC** (295 seconds). The frozen Apertus v1.5 8B backbone and the released 4,097-weight Foster-One head shared one native forward for each of 32 distinct inputs. The output was sealed before the independent CPU scorer read the references. The CPU job ran from **12:37:18 to 12:38:51 UTC**. The exact fractions, class recalls and paired error changes are available in the unchanged row-free aggregate. [Machine-readable result](results.json)

El 5 de diciembre de 2026, la ejecución privada en T4 transcurrió entre las **12:30:25 y las 12:35:20 UTC** (295 segundos). El modelo Apertus v1.5 8B congelado y el clasificador Foster-One publicado, con 4.097 pesos, compartieron una pasada nativa por cada una de las 32 entradas distintas. Las predicciones se sellaron antes de que el evaluador independiente consultara las respuestas de referencia. La evaluación en CPU se ejecutó de **12:37:18 a 12:38:51 UTC**. El archivo agregado original conserva las fracciones exactas, la sensibilidad por clase y los cambios de error emparejados. [Resultado en formato JSON](results.json)

| Evidence / Evidencia | SHA-256 |
|---|---|
| Native predictions / Predicciones nativas | `675d90f797448b61f024141e9f6ed8dc501f0e9577db4b951ed1309da0df102c` |
| Prediction seal / Sello de predicciones | `c6a7e3602be1feec0b883d899d22c0cb7080b9e99276f18f1ac6a8e9fb8a6529` |
| Independent CPU receipt / Comprobante de la CPU independiente | `2cf435df782df5879d26f0a6c1e0cb8134b4e7d7601a89b3fdc89341fcd0b8cb` |
| Published aggregate / Agregado publicado (4,946 bytes) | `774827f142af8bb01c7baeefae5751402224ebdb5bfea33b620392fddf67db0d` |
