# Foster One

Foster One trains a pay/hold adapter for structured invoices on a frozen Apertus 8B model. The Ubuntu CPU target checks the synthetic corpus. Its two tests validate 32 training rows and 16 evaluation rows across four languages, including paired invoices and disjoint suppliers.

Foster One entrena un adaptador para decidir si se paga o retiene una factura sobre el modelo Apertus 8B congelado. En Ubuntu, dos pruebas de CPU validan 32 facturas ficticias de entrenamiento y 16 de evaluación en cuatro idiomas, con pares de facturas y proveedores distintos en cada conjunto.

## CPU

With Docker Compose on Linux, run the following from this repository. The verifier exits with the test result and needs no credentials, GPU or weights. The Compose file is for local development. / En Linux, ejecuta estos comandos desde el repositorio. El verificador termina con el resultado de las pruebas y funciona sin credenciales, GPU ni pesos. El archivo Compose es para desarrollo local.

```sh
docker compose --env-file .env.example config --quiet
docker compose run --rm --build verify
```

On Apple silicon, these commands use the native ARM64 CPU target. The installed Apple `container` CLI 1.0.0 (`ee848e3`) exposed these flags in help. Its runtime was unregistered, so native execution remains unverified. Use a patched CLI release. / En Apple silicon, estos comandos seleccionan ARM64. Se comprobaron las opciones en la ayuda de la CLI 1.0.0. El servicio local estaba sin registrar y queda pendiente la ejecución nativa. Utiliza una versión con las correcciones de seguridad.

```sh
container build --platform linux/arm64 --target verify --tag foster-one-verify:dev .
container run --rm --platform linux/arm64 --cpus 1 --memory 256M --network none --read-only --cap-drop ALL foster-one-verify:dev
```

## Azure GPU

The default Dockerfile target builds the historical batch worker from its digest-pinned private parent image. The `ops/Dockerfile` path accepts the same repository context and `NATIVE_IMAGE` build argument. Registry pull access is required. Production dispatch uses the existing private Azure Container Apps job and its managed identity. / El destino predeterminado compila el proceso por lotes a partir de la imagen privada fijada por su huella. Se necesita acceso de lectura al registro. En producción se utiliza la tarea privada de Azure Container Apps y su identidad administrada.

```sh
docker build --platform linux/amd64 --target worker --tag foster-one-worker:dev .
```

For development on a Linux NVIDIA T4 host with Azure managed identity, configure the required values in an ignored local `.env` using `.env.example`. Allow enough writable scratch space for the pinned 8B snapshot. Use a fresh UUIDv4 for each run. Supply the optional training blob and its SHA-256 together, or leave both empty for the synthetic corpus. / Para desarrollo en un equipo Linux con NVIDIA T4 e identidad administrada de Azure, configura las variables en el archivo local `.env` a partir de `.env.example`. Reserva espacio de escritura para la base 8B y usa un UUIDv4 nuevo por ejecución. Para el corpus ficticio, deja vacíos los dos campos opcionales de datos.

```sh
docker compose --profile azure-gpu run --rm --build worker
```

The GPU job emits the adapter weights, metadata and receipts to Azure Blob Storage. The CPU corpus test exercises neither the 8B model nor the trained heads. / El proceso GPU guarda los pesos, los metadatos y los comprobantes en Azure Blob Storage. Las pruebas de CPU del corpus solo comprueban los datos ficticios. [GPU release / Ejecución GPU](evidence/organizer-t4/release.json) · [Adapter package / Paquete de adaptadores](hub/README.md) · [Model card & benchmarks / Ficha del modelo y evaluaciones](hub/model-card.md)

The focused-evidence diagnostic compares the released T4 head and its frozen base on two previously evaluated invoice cohorts. El diagnóstico con campos corregidos compara el adaptador publicado para T4 y su modelo base en dos grupos de facturas evaluados anteriormente. [Run the comparison / Ejecutar la comparación](ops/focused_head_probe/README.md)
