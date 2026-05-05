# Parlor

온디바이스, 실시간 멀티모달 AI. 기기에서 완전히 로컬로 실행되는 AI와 음성 및 시각 대화를 나누세요.

Parlor는 음성과 시각 이해를 위해 [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it)를, 음성 합성을 위해 [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M)를 사용합니다. 마이크로 말하고 카메라를 보여주면, 로컬에서 모든 것이 작동합니다.

https://github.com/user-attachments/assets/cb0ffb2e-f84f-48e7-872c-c5f7b5c6d51f

> **연구용 프리뷰입니다.** 초기 실험 단계입니다. 거친 부분과 버그가 있을 수 있습니다.

## 왜?

[가정용 서버에서 완전히 무료로 실행되는 음성 AI](https://www.fikrikarim.com/bule-ai-initial-release/)를 만들어 사람들이 영어 speaking을 배우도록 돕고 있습니다. 수백 명의 월간 활성 사용자가 있고, 서버 비용 없이 지속 가능하게 만드는 방법을 고민하고 있었습니다.

당연한 해결책: 모든 것을 온디바이스에서 실행하여 서버 비용을 없앱니다. 6개월 전만 해도 음성 모델을 실시간으로 실행하려면 RTX 5090이 필요했습니다.

Google이 방금 내 M3 Pro에서 실시간으로 실행할 수 있는 강력하고 작은 모델을 출시했습니다. 비전도 함께요! 코딩 에이전트 같은 건 할 수 없지만, 언어 학습을 하는 사람들에게 게임 체인저입니다. 몇 년 후에는 사람들이 이걸 휴대폰에서 로컬로 실행할 수 있게 될 겁니다. 카메라로 물체를 비추고 그것에 대해 이야기할 수 있습니다. 이 모델은 다국어라서 언제든 모국어로 되돌아갈 수 있습니다. 이것은 essentially OpenAI가 몇 년 전 데모했던 것입니다.

## 작동 방식

```
브라우저 (마이크 + 카메라)
    │
    │  WebSocket (오디오 PCM + JPEG 프레임)
    ▼
FastAPI 서버
    ├── Gemma 4 E2B (llama.cpp, GPU)  →  음성 + 비전 이해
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
- Apple Silicon이 있는 macOS, 또는 지원되는 GPU가 있는 Linux
- 모델용 약 3GB의 여유 RAM

## 빠른 시작

```bash
git clone https://github.com/fikrikarim/parlor.git
cd parlor

# uv가 없으면 설치
curl -LsSf https://astral.sh/uv/install.sh | sh

cd src
uv sync
uv run python server.py
```

[http://localhost:8000](http://localhost:8000)을 열고, 카메라와 마이크 접근을 허용하고, 대화를 시작하세요.

첫 실행 시 모델이 자동으로 다운로드됩니다 (Gemma 4 E2B용 약 2GB, TTS 모델 추가).

## 환경 설정

| 변수     | 기본값                        | 설명                                              |
| ---------- | ------------------------------ | ---------------------------------------------------- |
| `MODEL_PATH` | HuggingFace에서 자동 다운로드 | 로컬 `gemma-4-E2B-it.gguf` 파일 경로            |
| `PORT`       | `8000`                         | 서버 포트                                           |

## 성능 (Apple M3 Pro)

| 단계                            | 시간          |
| -------------------------------- | ------------- |
| 음성 + 비전 이해                | ~1.8-2.2초     |
| 응답 생성 (~25 토큰)             | ~0.3초        |
| 텍스트-투-스피치 (1-3문장)       | ~0.3-0.7초    |
| **전체 end-to-end**              | **~2.5-3.0초** |

GPU (Apple M3 Pro) 디코딩 속도: ~83 토큰/초.

## 프로젝트 구조

```
src/
├── server.py              # FastAPI WebSocket 서버 + Gemma 4 추론
├── tts.py                 # 플랫폼 인식 TTS (Mac에서 MLX, Linux에서 ONNX)
├── index.html             # 프론트엔드 UI (VAD, 카메라, 오디오 재생)
├── pyproject.toml         # 의존성
└── benchmarks/
    ├── bench.py           # End-to-end WebSocket 벤치마크
    └── benchmark_tts.py   # TTS 백엔드 비교
```

## 엣지 디바이스 지원

llama.cpp를 사용하여 다양한 하드웨어에서 실행 가능:

### 지원되는 플랫폼

| 플랫폼 | GPU 가속 | 상태 |
|--------|----------|------|
| **NVIDIA (CUDA)** | ✅ | 권장 (RTX 3060+) |
| **Apple Silicon** | ✅ (Metal) | M1/M2/M3 최적 |
| **AMD (ROCm)** | ✅ | Linux만 |
| **Intel GPU** | ✅ (SYCL) | 실험적 |
| **CPU only** | ❌ | 모든 플랫폼 |

### Linux (NVIDIA GPU)

```bash
# 필수 시스템 라이브러리
sudo apt-get install build-essential libgomp1 libglib2.0-0

# CUDA 12.4+ 필요 (nvidia-smi로 확인)
nvidia-smi

# 프로젝트 설치
cd src
uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
uv sync
```

### Linux (CPU only)

```bash
sudo apt-get install build-essential libgomp1 libglib2.0-0

cd src
uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
uv sync
```

### macOS (Apple Silicon)

```bash
cd src
uv pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal
uv sync
```

## 감사의 말

- [Gemma 4](https://ai.google.dev/gemma) by Google DeepMind
- [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) by Andrey Betlen
- [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) TTS by Hexgrad
- [Silero VAD](https://github.com/snakers4/silero-vad) 브라우저 음성 활동 감지용

## 라이선스

[Apache 2.0](LICENSE)
