#!/bin/bash
# Backend setup and startup script

echo "🚀 IDP Drug Discovery Backend"
echo "=============================="
echo ""

# Check Redis
if ! redis-cli ping &>/dev/null; then
    echo "⚠️  Redis not running. Starting..."
    redis-server --daemonize yes
    sleep 2
fi

if redis-cli ping | grep -q "PONG"; then
    echo "✅ Redis: Running"
else
    echo "❌ Redis: Failed to start"
    exit 1
fi

echo ""
echo "📋 Commands:"
echo "  API Server:  uvicorn main:app --reload --port 8000"
echo "  Worker:      celery -A worker worker --pool=solo --loglevel=info"
echo ""
