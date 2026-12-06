FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip==26.3 && \
    pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md Makefile ./

RUN pip install --no-cache-dir --no-deps -e .

CMD ["python", "-m", "yubi_valuation.cli", "run"]
