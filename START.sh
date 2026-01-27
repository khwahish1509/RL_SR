#!/bin/bash
# Complete startup script for IDP Drug Discovery Platform

echo "🚀 Starting IDP Drug Discovery Platform"
echo "========================================"
echo ""

# Check if Redis is running
if ! redis-cli ping &>/dev/null; then
    echo "Starting Redis..."
    redis-server --daemonize yes
    sleep 2
fi

echo "✅ Redis: Running"
echo ""
echo "Open 3 terminals and run:"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TERMINAL 1 - Backend API"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "cd webapp/backend"
echo "source ../../.venv/bin/activate"
echo "uvicorn main:app --reload --port 8000"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TERMINAL 2 - Celery Worker"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "cd webapp/backend"
echo "source ../../.venv/bin/activate"
echo "celery -A worker worker --pool=solo --loglevel=info"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "TERMINAL 3 - Frontend"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "cd webapp/frontend"
echo "npm run dev"
echo ""
echo "Then open: http://localhost:3000"
echo ""
