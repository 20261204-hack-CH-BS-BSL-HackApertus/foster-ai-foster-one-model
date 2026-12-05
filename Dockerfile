ARG NATIVE_IMAGE=acrapertus8e27a79552.azurecr.io/workbench/foster-loopback@sha256:ee172b19ab37bb3dbed6a4ce09558ad555b62d3a4deaa317e52295d164506349

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS verify
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/foster-one
ENV PYTHONDONTWRITEBYTECODE=1
COPY corpus/__init__.py corpus/generate.py corpus/test_generate.py ./corpus/
USER 65534:65534
RUN python3 -m unittest -v corpus.test_generate
CMD ["python3", "-m", "unittest", "-v", "corpus.test_generate"]

FROM ${NATIVE_IMAGE} AS worker
WORKDIR /opt/foster-one
ENV PYTHONPATH=/opt/foster-one:/opt/foster/service:/opt/selfhost
COPY train_adapter.py adaptation.py ./
COPY corpus ./corpus
COPY ops/cloud_train.py ./ops/
RUN python3 -m unittest discover -s corpus -p 'test_*.py' && python3 -c "from ops.cloud_train import run"
CMD ["python3", "/opt/foster-one/ops/cloud_train.py"]
