FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e ".[web]"
EXPOSE 8000 8501
CMD ["freestyleclf", "serve-api", "--backend", "demo", "--host", "0.0.0.0"]
