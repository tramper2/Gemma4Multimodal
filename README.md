# Gemma4Multimodal

온디바이스, 실시간 멀티모달 AI. 기기에서 완전히 로컬로 실행되는 AI와 음성 및 이미지 인식이 가능합니다.
영어를 공부하고 싶은데 쑥스럽다 로컬에서 실행되기때문에 외부로 유출되지 않습니다
한국어로 말해도 영어로 답변하기 때문에 자연스럽게 질의응답을 하다가 자신감이 붙으면 영어로 질문과 대답을 하도록 유도합니다

이 프로젝트는 [fikrikarim/parlor](https://github.com/fikrikarim/parlor)에서 영감을 받아 Ollama를 사용하도록 개선했습니다.

## 변경 사항

- **LiteRT-LM → Ollama**: 더 나은 GPU 가속 및 모델 관리
- **WSL2 최적화**: WebGPU 제한 해결, CUDA 13 지원
- **다양한 백엔드**: CUDA, Metal, ROCm, CPU 지원 (Ollama 자동 감지)

모든 것을 온디바이스에서 실행하여 서버 비용을 없앱니다.

## 작동 방식

```
브라우저 (마이크 + 카메라)
    │
    │  WebSocket (오디오 PCM + JPEG 프레임)
    ▼
FastAPI 서버
    ├── Gemma 4 E2B (Ollama, GPU)  →  음성 + 비전 이해
    └── Kokoro TTS (Mac에서 MLX, Linux에서 ONNX)  →  음성 응답
    │
    │  WebSocket (스트리밍 오디오 청크)
    ▼
브라우저 (재생 + 전사)
```

- **음성 활동 감지** 브라우저 내 ([Silero VAD](https://github.com/ricky0123/vad)). 핸즈프리, 푸시투토크 없음.
- **바지-인(Barge-in).** AI가 말하는 도중에 말해서 중단시키기.
- **문장 단위 TTS 스트리밍.** 전체 응답이 생성되기 전에 오디오 재생 시작.

## 요구사항

- Python 3.12+
- WSL2 with NVIDIA GPU (권장) 또는 CPU
- Ollama 0.23.0+
- 모델용 약 8GB의 여유 RAM

## 빠른 시작

```bash
git clone https://github.com/tramper2/Gemma4Multimodal.git
cd Gemma4Multimodal

# uv가 없으면 설치
curl -LsSf https://astral.sh/uv/install.sh | sh

cd src

# Ollama가 설치되어 있어야 합니다
curl -fsSL https://ollama.com/install.sh | sh

# Gemma 4 E2B 모델 pull (7.2GB, 멀티모달 지원)
ollama pull gemma4:e2b

# 또는 경량 모델 (3.5GB, 텍스트 전용)
ollama pull gemma4:e2b-text

# 의존성 설치
uv sync

# 서버 실행 (한 줄 명령)
./start.sh
```

[http://localhost:8000](http://localhost:8000)을 열고, 카메라와 마이크 접근을 허용하고, 대화를 시작하세요.

## 환경 설정

| 변수     | 기본값                        | 설명                                              |
|----------|------------------------------|----------------------------------------------------|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama 서버 주소                                   |
| `OLLAMA_MODEL` | `gemma4:e2b`               | 사용할 모델 (`gemma4:e2b` 또는 `gemma4:e2b-text`)   |
| `WHISPER_MODEL` | `medium`               | Whisper STT 모델 크기 (`tiny`, `base`, `small`, `medium`, `large`) |
| `PORT`       | `8000`                         | 서버 포트                                           |

## Ollama 모델

Ollama는 자동으로 CUDA 13 GPU 가속을 감지하고 사용합니다.

### 사용 가능한 모델

```bash
# 전체 멀티모달 모델 (7.2GB)
ollama pull gemma4:e2b

# 경량 텍스트 전용 모델 (3.5GB)
ollama pull gemma4:e2b-text
```

### GPU 지원 확인

```bash
# Ollama가 GPU를 사용하는지 확인
nvidia-smi
```

## 음성 인식 (Whisper)

OpenAI Whisper를 사용하여 음성을 텍스트로 변환합니다. 한국어 인식을 위해 `medium` 모델을 기본으로 사용합니다.

### Whisper 모델 크기별 특징

| 모델 | 크기 | 정확도 | 속도 | 권장 용도 |
|------|------|--------|------|-----------|
| `tiny` | ~39MB | 낮음 | 매우 빠름 | 빠른 테스트 |
| `base` | ~74MB | 보통 | 빠름 | 기본 사용 |
| `small` | ~244MB | 좋음 | 보통 | 균형형 |
| `medium` | ~769MB | 아주 좋음 | 느림 | **한국어 권장** |
| `large` | ~1.5GB | 최고 | 매우 느림 | 최고 정확도 |

### Whisper 모델 변경

```bash
# 더 작은 모델 (빠르지만 정확도 낮음)
export WHISPER_MODEL="base"

# 더 큰 모델 (느리지만 정확도 높음)
export WHISPER_MODEL="large"

./start.sh
```

## 성능

| 하드웨어 | 추론 속도 |
|----------|----------|
| NVIDIA RTX 4090 | ~80-100 토큰/초 |
| Apple M3 Pro | ~60-80 토큰/초 |
| CPU (modern) | ~10-20 토큰/초 |

| 단계                            | 시간 (CPU)    |
| -------------------------------- | ------------- |
| 음성 + 비전 이해                | ~3-5초     |
| 응답 생성 (~25 토큰)             | ~1-2초        |
| 텍스트-투-스피치 (1-3문장)       | ~0.3-0.7초    |
| **전체 end-to-end**              | **~4-7초** |

## 프로젝트 구조

```
src/
├── server.py              # FastAPI WebSocket 서버 + Gemma 4 추론 (Ollama)
├── tts.py                 # 플랫폼 인식 TTS (Mac에서 MLX, Linux에서 ONNX)
├── index.html             # 프론트엔드 UI (VAD, 카메라, 오디오 재생)
├── pyproject.toml         # 의존성
└── benchmarks/
    ├── bench.py           # End-to-end WebSocket 벤치마크
    └── benchmark_tts.py   # TTS 백열드 비교
```

## 엣지 디바이스 지원

Ollama를 사용하여 다양한 하드웨어에서 실행 가능:

### 지원되는 플랫폼

| 플랫폼 | GPU 가속 | 상태 |
|--------|----------|------|
| **NVIDIA (CUDA)** | ✅ | 권장 (RTX 3060+, CUDA 13 지원) |
| **Apple Silicon** | ✅ (Metal) | M1/M2/M3 최적 |
| **AMD (ROCm)** | ✅ | Linux만 |
| **Intel GPU** | ✅ (SYCL) | 실험적 |
| **CPU only** | ✅ | 모든 플랫폼 |

### Linux (NVIDIA GPU)

```bash
# Ollama가 자동으로 CUDA를 감지합니다
nvidia-smi  # CUDA 13 확인

## Ollama 모델 직접 생성 (선택사항)

직접 GGUF 파일로 모델을 생성하려면:

```bash
# GGUF 파일 다운로드
mkdir -p ollama_models
cd ollama_models

wget https://huggingface.co/bartowski/google_gemma-4-E2B-it-GGUF/resolve/main/google_gemma-4-E2B-it-Q4_K_M.gguf

# Modelfile 작성
cat > Modelfile << 'EOF'
FROM ./google_gemma-4-E2B-it-Q4_K_M.gguf
PARAMETER num_ctx 8192
PARAMETER temperature 0.7
SYSTEM You are a helpful AI assistant.
EOF

# 모델 생성
ollama create my-gemma4:e2b -f Modelfile

# 사용
export OLLAMA_MODEL="my-gemma4:e2b"
```

## 감사의 말

- 영감을 얻은 프로젝트: [fikrikarim/parlor](https://github.com/fikrikarim/parlor)
- [Gemma 4](https://ai.google.dev/gemma) by Google DeepMind
- [Ollama](https://ollama.com) for LLM runtime
- [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) TTS by Hexgrad
- [Silero VAD](https://github.com/snakers4/silero-vad) 브라우저 음성 활동 감지용

## 라이선스

MIT
