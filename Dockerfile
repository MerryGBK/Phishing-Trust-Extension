# Dockerfile
# ----------
# Containerises the FastAPI backend (O2 / Architecture Overview Section
# 2.1: "backend hosted within a Docker containerised environment").
#
# Builds a LEAN image using requirements-api.txt (not the full
# requirements.txt) - see that file's own comments for exactly why
# TensorFlow, tqdm, and pytest are excluded here without losing any
# runtime functionality.
#
# BUILD (from the project root, where this file lives):
#   docker build -t phishing-trust-extension-api .
#
# RUN (API keys are injected at runtime, never baked into the image -
# same "never commit secrets" principle as the GitHub repo):
#   docker run -p 8000:8000 --env-file .env phishing-trust-extension-api
#
# Or simply: docker compose up   (see docker-compose.yml)

FROM python:3.10-slim

WORKDIR /app

# Only requirements-api.txt is copied first (not the whole project) so
# Docker's layer cache can skip the slow `pip install` step on rebuilds
# where only source code changed, not dependencies.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Only the two directories the API actually needs at runtime - not
# data/ (raw datasets, only needed for training), not tests/, not
# notebooks/, not extension/ (the Chrome extension is a separate,
# unrelated artefact from this backend container).
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8000

# 0.0.0.0, not 127.0.0.1: inside a container, the API must listen on
# all interfaces to be reachable from outside the container via the
# port mapping (-p 8000:8000) - 127.0.0.1 would only accept connections
# from inside the container itself.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
