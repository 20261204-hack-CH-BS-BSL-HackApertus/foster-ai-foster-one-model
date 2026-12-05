# Use the conditional competition writer

On December 5, 2026, the dispatcher closed the proposed competition run at approximately 13:13 UTC. The 197 original cases and 11 replacements had passed separate verification. The dispatcher was still waiting for the combined source grant, full case records and audited primary package. The selected 720-second limit required an initial claim by 13:18 UTC before model loading. The competition deadline was set for 13:30 UTC. This method produced zero competition predictions, CSVs or submissions. [Historical 32-case results](results.md) · [Competition run record](competition-run-status.json)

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

### Managed candidate image

On December 5, 2026, Azure Container Registry built the private candidate image from five allowlisted source files (17,920 bytes). Run `dtnw` started at 12:42:38.267890 UTC and finished at 12:44:50.957461 UTC. The registry independently returned the same image digest. Seven Ubuntu checks passed using fictional records and storage held in memory. Nine simulated socket and process audit events were blocked by the CPython hook. These receipts cover the image build and interpreter-level checks. They contain zero hidden competition forecasts and provide no evidence of kernel-level isolation. [Image, base, source and receipt digests](candidate-image.json)

The release adds the private managed entry point at `/opt/head/transport_208.py` and the repository's candidate writer at `/opt/head/candidate.py`. Its pinned base supplies the historical native loader and private source bridge. An authorized operator with the image already pulled into the team sandbox can inspect the two added files using the commands below. Set `IMAGE_REPOSITORY` to the team's authorized repository and `NEW_PRIVATE_DIR` to a new directory inside the approved private workspace. Keep the managed entry point within that workspace. [Separate 32-case native T4 results](results.md)

## Uso en español

El 5 de diciembre de 2026, la persona responsable cerró el intento de ejecución hacia las 13:13 UTC. Los 197 casos originales y los 11 de sustitución habían superado sus respectivas verificaciones. Faltaban la autorización conjunta de origen, los registros completos y el paquete principal auditado. El límite de 720 segundos exigía registrar el inicio antes de cargar el modelo, a más tardar a las 13:18 UTC. El plazo del concurso estaba fijado para las 13:30 UTC. Este método produjo cero predicciones de concurso, archivos CSV y envíos. [Resultados del estudio de 32 casos](results.md) · [Registro de ejecución](competition-run-status.json)

Antes de ejecutar el comando, el operador comprueba que se cumplió el criterio registrado para las 24 facturas, revisa las aprobaciones erróneas y obtiene la autorización expresa de quien dirige la participación. Un custodio verifica los 208 registros originales del método de extracción, sus campos impresos y las comprobaciones del registro. El comando necesita las huellas autenticadas de la entrada, del resultado de evaluación, de la custodia y de la autorización.

La ejecución completa utiliza una pasada real del modelo por factura. El archivo de salida conserva los 200 registros en el orden oficial y reproduce exactamente los bytes de la extracción de cada uno. Los ocho controles se documentan en el comprobante privado. La decisión de enviar el archivo corresponde a la persona autorizada para Kaggle. [Comprobante de las once pruebas sintéticas](candidate-preparation.json)

### Imagen administrada del candidato

El 5 de diciembre de 2026, Azure Container Registry compiló la imagen privada a partir de cinco archivos de código autorizados (17.920 bytes). La ejecución `dtnw` comenzó a las 12:42:38.267890 UTC y terminó a las 12:44:50.957461 UTC. Una consulta independiente al registro confirmó la misma huella de imagen. Las siete comprobaciones en Ubuntu utilizaron registros ficticios y almacenamiento en memoria. El mecanismo de auditoría de CPython bloqueó nueve eventos simulados de red y procesos. Los comprobantes documentan la compilación y las pruebas del intérprete. No contienen predicciones sobre facturas ocultas ni acreditan el aislamiento del núcleo del sistema. [Huellas de la imagen, la base, el código y los comprobantes](candidate-image.json)

La imagen incorpora el punto de entrada privado en `/opt/head/transport_208.py` y el generador del candidato del repositorio en `/opt/head/candidate.py`. La imagen base aporta el cargador nativo histórico y el módulo privado de acceso a los datos. Un operador autorizado que ya disponga de la imagen en el entorno privado del equipo puede recuperar los dos archivos con estos comandos. Asigne a `IMAGE_REPOSITORY` el repositorio autorizado y a `NEW_PRIVATE_DIR` un directorio nuevo dentro del espacio privado aprobado. El punto de entrada debe permanecer en ese espacio. [Resultados de la prueba nativa separada de 32 casos en T4](results.md)

```sh
set -eu
umask 077
mkdir -m 700 -- "$NEW_PRIVATE_DIR"
cd -- "$NEW_PRIVATE_DIR"
digest=sha256:73e1d9c9f5d5117c60eb11955669f3c827798bc591c91132ad316f7342a42d3e
cid=$(docker create --platform=linux/amd64 --pull=never --network=none \
  --entrypoint=/bin/false "$IMAGE_REPOSITORY@$digest")
trap 'docker rm -v "$cid" >/dev/null' EXIT
docker cp "$cid:/opt/head/candidate.py" ./candidate.py
docker cp "$cid:/opt/head/transport_208.py" ./transport_208.py
chmod 600 candidate.py transport_208.py
sha256sum --check --status <<'SUMS'
0de29309e8c1d00697f57ec75f4089bb5b3ed5010785a91274e1853486d79de1  candidate.py
36c0c3570c61ba726f684cedb7247e1f96bc51627d8da517895b05b37dc65891  transport_208.py
SUMS
```
