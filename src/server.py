"""Parlor — on-device, real-time multimodal AI (voice + vision)."""

import asyncio
import base64
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

import tts

# Model configuration - Gemma 4 multimodal GGUF
# Alternative repos: "bartowski/google_gemma-4-E2B-it-GGUF", "lmstudio-community/gemma-4-E2B-it-GGUF"
HF_REPO = "bartowski/google_gemma-4-E2B-it-GGUF"
HF_FILENAME = "google_gemma-4-E2B-it-Q4_K_M.gguf"
MMproj_REPO = "bartowski/google_gemma-4-E2B-it-GGUF"
MMproj_FILENAME = "google_gemma-4-E2B-it-mmproj-Q4_K_M.gguf"


def resolve_model_paths() -> tuple[str, str | None]:
    """Resolve model and mmproj file paths."""
    model_path = os.environ.get("MODEL_PATH", "")
    if model_path:
        # If user provided a path, try to find mmproj in same directory
        base_dir = Path(model_path).parent
        mmproj_path = base_dir / "google_gemma-4-E2B-it-mmproj-Q4_K_M.gguf"
        if mmproj_path.exists():
            return model_path, str(mmproj_path)
        return model_path, None

    print(f"Downloading {HF_REPO}/{HF_FILENAME} (first run only)...")
    model_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)

    # Download mmproj for vision support
    print(f"Downloading {MMproj_REPO}/{MMproj_FILENAME} for vision support...")
    mmproj_path = hf_hub_download(repo_id=MMproj_REPO, filename=MMproj_FILENAME)

    return model_path, mmproj_path


MODEL_PATH, MMPROJ_PATH = resolve_model_paths()

SYSTEM_PROMPT = (
    "You are a friendly, conversational AI assistant. The user is talking to you "
    "through a microphone and showing you their camera. "
    "You MUST always use the respond_to_user tool to reply. "
    "First transcribe exactly what the user said, then write your response."
)

SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')

llm = None
tts_backend = None


def load_models():
    """Load the LLM model and TTS backend."""
    global llm, tts_backend
    print(f"Loading Gemma 4 from {MODEL_PATH}...")

    # Load Gemma 4 (CPU mode - for GPU support, rebuild with CUDA)
    llm = Llama(
        model_path=MODEL_PATH,
        n_gpu_layers=0,  # CPU only
        n_ctx=4096,
        verbose=True,
        n_threads=8,  # Use multiple CPU threads
    )

    # Load vision encoder if mmproj is available
    if MMPROJ_PATH:
        from llama_cpp.llama_chat_format import Gemma4ChatHandler
        chat_handler = Gemma4ChatHandler(clip_model_path=MMPROJ_PATH)
        llm.set_chat_handler(chat_handler)
        print("Vision support enabled.")
    else:
        print("Warning: No mmproj file found, vision support disabled.")

    print("Engine loaded.")

    tts_backend = tts.load()


@asynccontextmanager
async def lifespan(app):
    """Application lifespan manager."""
    await asyncio.get_event_loop().run_in_executor(None, load_models)
    yield


app = FastAPI(lifespan=lifespan)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences for streaming TTS."""
    parts = SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in parts if s.strip()]


@app.get("/")
async def root():
    """Serve the frontend HTML page."""
    return HTMLResponse(content=(Path(__file__).parent / "index.html").read_text())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """Handle WebSocket connections for multimodal chat."""
    await ws.accept()

    # Per-connection tool state
    tool_result = {}

    def respond_to_user(transcription: str, response: str) -> str:
        """Respond to the user's voice message.

        Args:
            transcription: Exact transcription of what the user said in the audio.
            response: Your conversational response to the user. Keep it to 1-4 short sentences.
        """
        tool_result["transcription"] = transcription
        tool_result["response"] = response
        return "OK"

    # Define tools for function calling
    tools = [{
        "type": "function",
        "function": {
            "name": "respond_to_user",
            "description": "Respond to the user's voice message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "transcription": {
                        "type": "string",
                        "description": "Exact transcription of what the user said"
                    },
                    "response": {
                        "type": "string",
                        "description": "Your conversational response. Keep it to 1-4 short sentences."
                    }
                },
                "required": ["transcription", "response"]
            }
        }
    }]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    interrupted = asyncio.Event()
    msg_queue = asyncio.Queue()

    async def receiver():
        """Receive messages from WebSocket and route them."""
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                if msg.get("type") == "interrupt":
                    interrupted.set()
                    print("Client interrupted")
                else:
                    await msg_queue.put(msg)
        except WebSocketDisconnect:
            await msg_queue.put(None)

    recv_task = asyncio.create_task(receiver())

    try:
        while True:
            msg = await msg_queue.get()
            if msg is None:
                break

            interrupted.clear()

            # Build content array for multimodal input
            content = []

            # Add audio content (base64 encoded PCM)
            if msg.get("audio"):
                content.append({
                    "type": "audio",
                    "audio": {
                        "uri": f"data:audio;base64,{msg['audio']}"
                    }
                })

            # Add image content (base64 encoded JPEG)
            if msg.get("image"):
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{msg['image']}"
                    }
                })

            # Add context text
            if msg.get("audio") and msg.get("image"):
                content.append({
                    "type": "text",
                    "text": "The user just spoke to you (audio) while showing their camera (image). Respond to what they said, referencing what you see if relevant."
                })
            elif msg.get("audio"):
                content.append({
                    "type": "text",
                    "text": "The user just spoke to you. Respond to what they said."
                })
            elif msg.get("image"):
                content.append({
                    "type": "text",
                    "text": "The user is showing you their camera. Describe what you see."
                })
            else:
                content.append({
                    "type": "text",
                    "text": msg.get("text", "Hello!")
                })

            # Add user message
            messages.append({
                "role": "user",
                "content": content if len(content) > 1 else content[0]["text"]
            })

            # LLM inference
            t0 = time.time()
            tool_result.clear()

            response = await asyncio.get_event_loop().run_in_executor(
                None, lambda: llm.create_chat_completion(
                    messages=messages,
                    tools=tools,
                    tool_choice={"type": "function", "function": {"name": "respond_to_user"}},
                    temperature=0.7,
                    max_tokens=512,
                )
            )

            llm_time = time.time() - t0

            # Extract response from tool call
            choice = response["choices"][0]
            if choice.get("message", {}).get("tool_calls"):
                tool_call = choice["message"]["tool_calls"][0]
                args = json.loads(tool_call["function"]["arguments"])
                transcription = args.get("transcription", "")
                text_response = args.get("response", "")
                print(f"LLM ({llm_time:.2f}s) [tool] heard: {transcription!r} → {text_response}")
            else:
                transcription = None
                text_response = choice["message"]["content"]
                print(f"LLM ({llm_time:.2f}s) [no tool]: {text_response}")

            if interrupted.is_set():
                print("Interrupted after LLM, skipping response")
                continue

            reply = {
                "type": "text",
                "text": text_response,
                "llm_time": round(llm_time, 2)
            }
            if transcription:
                reply["transcription"] = transcription
            await ws.send_text(json.dumps(reply))

            if interrupted.is_set():
                print("Interrupted before TTS, skipping audio")
                continue

            # Streaming TTS: split into sentences and send chunks progressively
            sentences = split_sentences(text_response)
            if not sentences:
                sentences = [text_response]

            tts_start = time.time()

            # Signal start of audio stream
            await ws.send_text(json.dumps({
                "type": "audio_start",
                "sample_rate": tts_backend.sample_rate,
                "sentence_count": len(sentences),
            }))

            for i, sentence in enumerate(sentences):
                if interrupted.is_set():
                    print(f"Interrupted during TTS (sentence {i+1}/{len(sentences)})")
                    break

                # Generate audio for this sentence
                pcm = await asyncio.get_event_loop().run_in_executor(
                    None, lambda s=sentence: tts_backend.generate(s)
                )

                if interrupted.is_set():
                    break

                # Convert to 16-bit PCM and send as base64
                pcm_int16 = (pcm * 32767).clip(-32768, 32767).astype(np.int16)
                await ws.send_text(json.dumps({
                    "type": "audio_chunk",
                    "audio": base64.b64encode(pcm_int16.tobytes()).decode(),
                    "index": i,
                }))

            tts_time = time.time() - tts_start
            print(f"TTS ({tts_time:.2f}s): {len(sentences)} sentences")

            if not interrupted.is_set():
                await ws.send_text(json.dumps({
                    "type": "audio_end",
                    "tts_time": round(tts_time, 2),
                }))

    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        recv_task.cancel()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
