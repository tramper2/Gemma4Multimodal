#!/bin/bash
# Gemma4Multimodal 서버 시작 스크립트

cd "$(dirname "$0")/src"

# Ollama가 백그라운드에서 실행 중인지 확인
if ! pgrep -x "ollama" > /dev/null; then
    echo "Ollama 서버 시작 중..."
    ollama serve > /tmp/ollama.log 2>&1 &
    sleep 3
fi

# FastAPI 서버 시작
echo "FastAPI 서버 시작 중... (http://localhost:8000)"
uv run python server.py
