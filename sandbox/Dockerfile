# Agent sandbox: what a coding agent's tools run inside.
FROM python:3.12-slim
RUN pip install --no-cache-dir "numpy>=2,<3" pytest hypothesis
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY work.py /opt/work.py
WORKDIR /work
CMD ["sleep", "infinity"]
