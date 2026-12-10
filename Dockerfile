# Night Watch — production image (Person 1: Infra, Networking & Deployment)
#
# Deploys to Render / Hugging Face Spaces. The service MUST run with a single
# worker: session state is held in memory and must stay consistent across
# concurrent requests (spec.md §1).

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so the layer is cached across code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application source.
COPY app ./app
COPY pytest.ini ./
COPY spec.md ./

# Fail fast if the app cannot be imported.
RUN python -c "from app.main import app; print('Night Watch import OK')"

# Single worker: in-memory session state must not be split across processes.
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
