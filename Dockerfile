FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY examples ./examples
RUN pip install --no-cache-dir ".[dashboard]" \
    && useradd --create-home app \
    && mkdir -p examples/output && chown app examples/output

USER app
EXPOSE 8501
HEALTHCHECK CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"]
CMD ["backtester-dashboard", "--server.address=0.0.0.0", "--server.headless=true"]
