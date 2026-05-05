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
from ollama import Client
import whisper

import tts

# Ollama configuration
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e2b")

# Whisper configuration (use medium or larger for better Korean)
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "medium")  # tiny, base, small, medium, large

SYSTEM_PROMPT = (
    "You are a friendly, conversational AI assistant. The user is talking to you "
    "through a microphone and showing you their camera. "
    "Respond naturally and helpfully to what they say or ask."
)

SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')

ollama_client = None
whisper_model = None
tts_backend = None


def load_models():
    """Load the Ollama client, Whisper model, and TTS backend."""
    global ollama_client, whisper_model, tts_backend

    print(f"Connecting to Ollama at {OLLAMA_HOST}...")
    ollama_client = Client(host=OLLAMA_HOST)

    # Verify model is available
    try:
        models = ollama_client.list()
        model_names = [m.get('name', '') for m in models.get('models', [])]
        print(f"Available models: {model_names}")

        if OLLAMA_MODEL not in str(model_names):
            print(f"Model {OLLAMA_MODEL} not found. Pulling...")
            ollama_client.pull(OLLAMA_MODEL)
        print(f"Ollama ready with model: {OLLAMA_MODEL}")
    except Exception as e:
        print(f"Warning: Could not connect to Ollama: {e}")
        print("Make sure Ollama is running: ollama serve")

    # Load Whisper for speech-to-text
    print(f"Loading Whisper model ({WHISPER_MODEL_SIZE})...")
    whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
    print("Whisper loaded.")

    tts_backend = tts.load()
    print("All models loaded.")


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

    messages = []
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

            # Transcribe audio using Whisper
            user_text = None
            if msg.get("audio"):
                try:
                    # Decode base64 audio
                    audio_data = base64.b64decode(msg["audio"])
                    # Convert WAV bytes to audio array
                    import io
                    import wave
                    wav_io = io.BytesIO(audio_data)
                    with wave.open(wav_io, 'rb') as wav_file:
                        sample_rate = wav_file.getframerate()
                        frames = wav_file.getnframes()
                        audio_bytes = wav_file.readframes(frames)

                    # Transcribe with Whisper (Korean language specified)
                    audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    result = whisper_model.transcribe(audio_array, fp16=False, language="ko")
                    user_text = result["text"].strip()
                    print(f"Whisper transcription: {user_text}")

                    if not user_text:
                        user_text = "(speech not clear)"

                except Exception as e:
                    print(f"Whisper error: {e}")
                    user_text = "(could not transcribe audio)"

            # Get image if available
            image_base64 = msg.get("image")

            # Build user message content
            if user_text and image_base64:
                # Both speech and image
                content = f"{user_text}\n\n[The user is also showing their camera. Describe what you see if relevant to what they said.]"

                # Call Ollama with vision
                t0 = time.time()
                response = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: ollama_client.chat(
                        model=OLLAMA_MODEL,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": content, "images": [image_base64]}
                        ]
                    )
                )
                llm_time = time.time() - t0

            elif user_text:
                # Text only
                t0 = time.time()
                response = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: ollama_client.chat(
                        model=OLLAMA_MODEL,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_text}
                        ]
                    )
                )
                llm_time = time.time() - t0

            elif image_base64:
                # Image only
                content = "What do you see in this image?"
                t0 = time.time()
                response = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: ollama_client.chat(
                        model=OLLAMA_MODEL,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": content, "images": [image_base64]}
                        ]
                    )
                )
                llm_time = time.time() - t0

            else:
                # Neither text nor image - shouldn't happen
                continue

            if interrupted.is_set():
                print("Interrupted after LLM, skipping response")
                continue

            # Extract response
            text_response = response.get("message", {}).get("content", "")
            print(f"LLM ({llm_time:.2f}s): {text_response[:200]}...")

            reply = {
                "type": "text",
                "text": text_response,
                "llm_time": round(llm_time, 2)
            }
            if user_text:
                reply["transcription"] = user_text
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
                pcm_int16 = (pcm * 32767).clip(-32768, 32768).astype(np.int16)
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
