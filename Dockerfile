FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /artifact
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: --no-deps --timeout 120 \
        --index-url https://download.pytorch.org/whl/cpu -c requirements.txt torch \
    && python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
        filelock==4.3.2 fsspec==2026.9.0 Jinja2==3.1.6 MarkupSafe==3.0.4 \
        mpmath==1.3.0 networkx==3.7 python-dateutil==4.0.0 pytz==2026.6 \
        setuptools==84.2.1 sympy==1.14.0 typing-extensions==4.16.0 tzdata==2026.6 \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None"

COPY . .
ENTRYPOINT ["python", "run_tureis.py"]
CMD ["verify"]
