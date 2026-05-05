#!/bin/bash
# Gemma4Multimodal 서버 시작 스크립트 (GPU 모드)

cd "$(dirname "$0")/src"

# GPU 확인 및 표시
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU 감지됨"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1
    echo "CUDA 가속 활성화됨"
else
    echo "⚠️  GPU 감지되지 않음 (CPU 모드로 실행)"
fi

# Ollama가 백그라운드에서 실행 중인지 확인
if ! pgrep -x "ollama" > /dev/null; then
    echo "Ollama 서버 시작 중..."
    ollama serve > /tmp/ollama.log 2>&1 &
    sleep 3
fi

# FastAPI 서버 시작
echo ""
echo "FastAPI 서버 시작 중... (http://localhost:8000)"
uv run python server.py
