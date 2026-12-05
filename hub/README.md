# Prepare the private Foster-One package / Preparar el paquete privado de Foster-One

The private Hugging Face repository contains both trained decision heads and their loader at revision `1f28be7efe9697707d856f32a9e059b1c0295251`. On 5 December 2026 the team downloaded all ten release files from that revision and matched each SHA-256 to the tested package. Judges need a Hugging Face account with access. [Private model and files](https://huggingface.co/winsortf/foster-one/tree/1f28be7efe9697707d856f32a9e059b1c0295251) · [Publication receipt](publication.json)

El repositorio privado de Hugging Face contiene los dos adaptadores entrenados y su cargador en la revisión `1f28be7efe9697707d856f32a9e059b1c0295251`. El 5 de diciembre de 2026, el equipo descargó los diez archivos de esa revisión y comprobó que sus huellas SHA-256 coincidían con las del paquete probado. Para consultar el modelo, cada miembro del jurado necesita una cuenta de Hugging Face con acceso. [Modelo privado y archivos](https://huggingface.co/winsortf/foster-one/tree/1f28be7efe9697707d856f32a9e059b1c0295251) · [Registro de publicación](publication.json)

The exporter builds a Hugging Face model-card directory from the two original adapters, the fixed base manifest and reviewed inference modules. It verifies both artifact hashes and refuses a changed or incomplete existing package. Choose an access-controlled output folder outside version control. The generated card lists commands for an offline CPU check and GPU inference. [Model card / Ficha del modelo](model-card.md)

El exportador prepara una carpeta con la ficha del modelo, los dos adaptadores originales, el manifiesto de la base y los módulos de inferencia revisados. Comprueba las huellas de los adaptadores y detecta un paquete existente modificado o incompleto. Elige una carpeta privada fuera del control de versiones. La ficha incluye los comandos de comprobación en CPU y de inferencia en GPU.

Run from the model repository in the team's Linux sandbox. Set `H200_ADAPTER` and `T4_ADAPTER` to the original safetensors from the documented releases. Set `NF4_RUNTIME` to `model.py` from the team's independent 8B service revision `129cf91498d3477ae9608a2d1454809c921ee392f0815b7bbc8cfb1e365170b0`. Set `OUTPUT` to a new directory in an existing private parent. The exporter uses only Python's standard library and local inputs. [H200 training receipt](../brev/evidence.json) · [T4 release and restore evidence](../evidence/organizer-t4/release.json)

Ejecuta el comando desde el repositorio del modelo en el entorno Linux del equipo. Indica en `H200_ADAPTER` y `T4_ADAPTER` los archivos safetensors originales de los entrenamientos documentados. Indica en `NF4_RUNTIME` el archivo `model.py` de la revisión anterior del servicio 8B del equipo. Define `OUTPUT` como una carpeta nueva dentro de una carpeta privada existente. El proceso utiliza la biblioteca estándar de Python y los archivos locales.

```sh
python3 hub/export.py --h200 "$H200_ADAPTER" --t4 "$T4_ADAPTER" \
    --nf4-runtime "$NF4_RUNTIME" --output "$OUTPUT"
cd "$OUTPUT"
sha256sum -c SHA256SUMS
```

The private Azure build passed five loader tests. The CPU job then exercised both original adapters. La compilación privada en Azure superó cinco pruebas del cargador. A continuación, la tarea en CPU comprobó ambos adaptadores originales. [Verification results / Resultados de la verificación](verification.json)
