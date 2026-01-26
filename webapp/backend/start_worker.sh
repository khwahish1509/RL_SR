#!/bin/bash
# Start Celery worker

celery -A worker worker \
  --pool=solo \
  --loglevel=info \
  --concurrency=1 \
  --max-tasks-per-child=1
