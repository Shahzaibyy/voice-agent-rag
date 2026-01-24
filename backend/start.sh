#!/bin/bash

# Start script to run both FastAPI and Streamlit in the same container
# Uses uv run to ensure commands execute in the virtual environment

# Function to handle shutdown
cleanup() {
    echo "Shutting down services..."
    kill $FASTAPI_PID $STREAMLIT_PID 2>/dev/null
    exit 0
}

# Trap signals for graceful shutdown
trap cleanup SIGTERM SIGINT

# Ensure we're in the right directory
cd /app || exit 1

# Start FastAPI in background using uv run
echo "Starting FastAPI server on port 8000..."
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload &
FASTAPI_PID=$!

# Wait a moment for FastAPI to start
sleep 3

# Start Streamlit in background using uv run
echo "Starting Streamlit app on port 8501..."
uv run streamlit run streamlit_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false &
STREAMLIT_PID=$!

# Wait a moment for Streamlit to start
sleep 2

# Wait for both processes
echo "Both services are running:"
echo "  - FastAPI: http://localhost:8000"
echo "  - Streamlit: http://localhost:8501"
echo "  - API Docs: http://localhost:8000/docs"

# Wait for processes to finish
wait $FASTAPI_PID $STREAMLIT_PID
