ARG NATIVE_IMAGE
FROM ${NATIVE_IMAGE}
WORKDIR /opt/foster-one
ENV PYTHONPATH=/opt/foster-one:/opt/foster/service:/opt/selfhost
COPY train_adapter.py adaptation.py ./
COPY corpus ./corpus
COPY ops/cloud_train.py ./ops/
RUN python3 -m unittest discover -s corpus -p 'test_*.py' && python3 -c "from ops.cloud_train import run"
CMD ["python3", "/opt/foster-one/ops/cloud_train.py"]
