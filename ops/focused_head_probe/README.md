# Compare the released Foster-One payment head on corrected evidence

## English

The completed T4 comparison recovered two of three payables on the 24-supplier cohort, with one false approval and one false hold. [Measured results and paired comparisons](results.md)

This diagnostic compares the frozen Apertus token decision with the released Foster-One residual and with holding every invoice. It covers the eight previously inspected corrected training invoices and the 24 previously scored supplier cases. The native worker reads the focused extraction and its six as-of ledger flags. Each distinct prompt yields both model decisions from a single forward pass. The two cohorts have separate reported outcomes. The fixed design and source fingerprints are in [registration.json](registration.json).

Run these commands inside the approved private Linux sandbox. The historical paired-comparison runtime must expose the pinned `adaptation` and `model` modules and the T4 NF4-double FP32 profile. Use the verified projection of the two accepted evidence packets, the original model snapshot, and the two released adapter files. The private input contains the exact printed fields and six ledger flags for each opaque case hash. The GPU process requires no reference file.

```sh
python3 -B native.py --input "$INPUT" --input-sha256 "$INPUT_SHA" \
  --snapshot "$SNAPSHOT" --adapter "$ADAPTER" --output "$PREDICTIONS"
```

Before scoring, independently validate the completed native execution, its runtime image, input digest, case-to-prompt hashes and prediction digest. Supply the roster hash derived independently from the verified, label-free cases. It is the SHA-256 of compact, key-sorted JSON mapping each cohort name to its sorted case hashes. The reference holder reconstructs the two previously scored label sets only after verification and writes the sealed truth file privately. The separate CPU scoring step reads its pinned inputs and writes a row-free report.

```sh
python3 -B score.py --predictions "$PREDICTIONS" --predictions-sha256 "$PREDICTIONS_SHA" \
  --input-sha256 "$INPUT_SHA" --roster-sha256 "$ROSTER_SHA" \
  --truth "$TRUTH" --truth-sha256 "$TRUTH_SHA" > "$AGGREGATE"
```

The managed Ubuntu build passed all 30 synthetic tests. A separate private CPU job prepared all 32 inputs and reproduced their historical ledger flags before any new predictions. [Preparation receipt](preparation-proof.json)

All three arms use weighted extraction of 53/80 on the eight and 1169/1560 on the 24. The gate in the registration applies to the 24 suppliers and reports payment errors for review. This is an exploratory competition comparison using previously observed data. Operational payment release requires separate authorization and evidence. The synthetic tests use standard-library Python and run with `python3 -B -m unittest discover -s . -p 'test_*.py'`.

### Restore the measured cloud operator

Two historical cloud modules contain private storage coordinates. An authorized operator can verify or restore their exact bytes from an approved local source directory using `python3 -B restore_cloud_source.py --source "$AUTHORIZED_SOURCE" --output "$NEW_DIRECTORY"`. The working directory must contain both paths. The tool also accepts an already available local container image and socket through `--image` and `--socket`. It verifies the measured immutable image digest and both source file hashes. See `--help` for verify-only operation and the local image command. A managed Ubuntu run verified 22,334 bytes from both measured image sources and restored them to a writable private directory. The run checked their SHA-256 digests, sizes and file permissions.

## Español

En las 24 facturas de 24 proveedores, la prueba en T4 identificó dos de las tres facturas pagaderas, con una aprobación indebida y una retención indebida. [Resultados y comparaciones emparejadas](results.md)

Esta prueba compara la decisión del modelo Apertus congelado, el adaptador Foster-One publicado y la decisión de retener todas las facturas. Los ocho controles corregidos y las 24 facturas de proveedores ya se habían examinado. La prueba conserva por separado los resultados de ambos grupos. Para cada texto de entrada distinto, una pasada del modelo calcula la decisión base y la del adaptador a partir de los mismos campos impresos y seis comprobaciones del registro en la fecha de la factura. [Diseño y huellas de los archivos](registration.json)

Ejecute el primer comando en el entorno Linux privado autorizado, con el modelo y el adaptador comprobados. El proceso de GPU requiere una T4 con cuantización NF4 doble y cálculo FP32. El archivo de entrada privado vincula los dos grupos al documento, a su extracción y a las comprobaciones del registro. Antes de abrir las respuestas de referencia, un operador independiente comprueba la ejecución, la imagen, el conjunto de casos, los textos enviados y la huella de las predicciones. La huella del conjunto de casos se calcula a partir de un objeto JSON compacto con claves ordenadas y con la lista ordenada de huellas para cada grupo.

El segundo comando genera un informe agregado en CPU. La extracción ponderada es de 53/80 en los ocho casos y de 1169/1560 en los 24. El criterio registrado para estos últimos exige recuperar al menos dos de las tres facturas pagaderas, mejorar el producto por un mínimo de 0,025 frente a retener todas y mantener una mejora de la exactitud equilibrada al excluir a cualquier proveedor. El informe conserva los errores de aprobación y de retención. El ejercicio estudia la puntuación del concurso. Una orden de pago real requiere una evaluación y una autorización independientes.

La compilación en Ubuntu superó las 30 pruebas sintéticas. Un proceso separado en CPU preparó los 32 casos y comprobó sus datos registrales antes de generar las nuevas predicciones. [Comprobante de preparación](preparation-proof.json)

[Run a qualified candidate / Ejecutar un candidato que cumpla el criterio](candidate-instructions.md)

Para recuperar los dos módulos históricos privados, use `restore_cloud_source.py` con un directorio local autorizado o una imagen local ya disponible. El programa comprueba el tamaño y la huella de ambos archivos. La opción `--help` incluye las instrucciones.

La prueba en Ubuntu recuperó los 22.334 bytes de los dos archivos históricos y comprobó sus huellas, tamaños y permisos en un directorio privado con acceso de escritura.
