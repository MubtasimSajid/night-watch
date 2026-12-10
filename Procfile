# Night Watch — process manager entrypoint (Render / Heroku / HF Spaces).
#
# SINGLE WORKER ONLY. Session state lives in memory; a second worker would
# hold a second, divergent copy of the session registry and break the
# sequencing and idempotency guarantees in spec.md §3.
web: uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
