#!/bin/bash

# Setup script for backend API

echo "🔧 Setting up Backend API..."
echo "================================"

# Install Python dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

# Check if Redis is installed
if ! command -v redis-server &> /dev/null; then
    echo "⚠️  Redis not found. Installing..."
    
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        brew install redis
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
       sudo apt-get update
        sudo apt-get install redis-server -y
    fi
fi

# Start Redis
echo "🚀 Starting Redis..."
redis-server --daemonize yes

# Check Redis status
if redis-cli ping | grep -q "PONG"; then
    echo "✅ Redis is running"
else
    echo "❌ Redis failed to start"
    exit 1
fi

echo ""
echo "✅ Backend setup complete!"
echo ""
echo "To start the backend:"
echo "  1. Start API server: uvicorn main:app --reload --port 8000"
echo "  2. Start Celery worker: celery -A worker worker --loglevel=info"
echo ""
