# Use the conditional competition writer

An authorized operator can run `candidate.py` on the private Linux T4 sandbox after the fixed 24-invoice qualification passes and the competition owner grants a separate execution. An independent custodian checks all 208 focused checkpoint bytes against the accepted focused release and supplies the ordered custody map with a trusted SHA-256. The map binds each source record, extraction and ledger flags to the official 200-row CSV and eight controls. The operator authenticates the input, qualification, custody and owner authorization hashes through an independent channel before invoking the program.

```sh
python3 -B candidate.py --input "$INPUT" --input-sha256 "$INPUT_SHA" \
  --focused-csv "$FOCUSED_CSV" --template "$OFFICIAL_TEMPLATE" \
  --authority "$AUTHORITY" --authority-sha256 "$AUTHORITY_SHA" \
  --qualification "$RESULT" --qualification-sha256 "$RESULT_SHA" \
  --source-custody "$CUSTODY" --source-custody-sha256 "$CUSTODY_SHA" \
  --snapshot "$SNAPSHOT" --adapter "$ADAPTER" --output "$OUTPUT"
```

On a complete run, the output directory contains `candidate.csv` and `receipt.json`. Each of the 208 inputs receives its own shared raw/adapted forward. The 200 test rows stay in official order and preserve the exact original focused extraction CSV bytes. The custodian and sole uploader then verify the sealed result and decide whether to submit it. Eleven invented-fixture tests exercised this code in managed Ubuntu. [Synthetic verification](candidate-preparation.json)

## Uso en español

Antes de ejecutar el comando, el operador comprueba que se cumplió el criterio registrado para las 24 facturas, revisa las aprobaciones erróneas y obtiene la autorización expresa de quien dirige la participación. Un custodio verifica los 208 registros originales del método de extracción, sus campos impresos y las comprobaciones del registro. El comando necesita las huellas autenticadas de la entrada, del resultado de evaluación, de la custodia y de la autorización.

La ejecución completa utiliza una pasada real del modelo por factura. El archivo de salida conserva los 200 registros en el orden oficial y reproduce exactamente los bytes de la extracción de cada uno. Los ocho controles se documentan en el comprobante privado. La decisión de enviar el archivo corresponde a la persona autorizada para Kaggle. [Comprobante de las once pruebas sintéticas](candidate-preparation.json)
