"""
Jojo - a personal offline AI assistant.

  Brain  : Ollama running a local model (default: qwen3) -> free, no internet
  Voice  : edge-tts with a voice chosen BY NAME (Aria), not "the first in the list"
  Memory : memory.json -> facts about you, injected into every conversation
  Face   : static/index.html -> a glowing blue orb

Run:  python jojo.py   then open http://localhost:5000
"""

import asyncio
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

import edge_tts
import requests
from flask import Flask, jsonify, request, send_from_directory

BASE = Path(__file__).parent
MEMORY_FILE = BASE / "memory.json"
AUDIO_DIR = BASE / "audio"
AUDIO_DIR.mkdir(exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TAGS = "http://localhost:11434/api/tags"
# "qwen3" = 8B (needs a strong laptop). "qwen3:1.7b" or "qwen3:0.6b" = fast on any laptop.
# If this one is not downloaded, Jojo uses whichever qwen3 you have.
MODEL = os.environ.get("JOJO_MODEL", "qwen3")
BRAIN_TIMEOUT = 120  # seconds
VOICE_TIMEOUT = 20

# The voice is picked explicitly by its full name.
# Ahmed's bug: his code took voices[0] from the list, which was a male voice.
VOICE_EN = "en-US-AriaNeural"
VOICE_AR = "ar-SA-ZariyahNeural"  # female Arabic voice, used when the reply is Arabic

MAX_HISTORY = 20  # messages kept in short-term memory

app = Flask(__name__, static_folder="static")


class BrainError(Exception):
    pass
history: list[dict] = []


# ---------------------------------------------------------------- memory
def load_memory() -> dict:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    return {"name": "", "facts": []}


def save_memory(mem: dict) -> None:
    MEMORY_FILE.write_text(json.dumps(mem, ensure_ascii=False, indent=2), encoding="utf-8")


def learn_from(text: str) -> None:
    """Catch simple 'my name is X' / 'remember that ...' sentences and save them."""
    mem = load_memory()
    changed = False

    name = re.search(r"(?:my name is|call me|اسمي|سميني)\s+([^\s,.!?،]+)", text, re.I)
    if name:
        mem["name"] = name.group(1).strip()
        changed = True

    fact = re.search(r"(?:remember that|remember|تذكر(?:ي)?|احفظ(?:ي)?)\s+(.+)", text, re.I)
    if fact:
        f = fact.group(1).strip()
        if f and f not in mem["facts"]:
            mem["facts"].append(f)
            changed = True

    if changed:
        save_memory(mem)


def system_prompt() -> str:
    mem = load_memory()
    lines = [
        "You are Jojo (جوجو in Arabic), a friendly personal AI assistant with a warm female voice.",
        "Keep answers short (1-3 sentences) because they are spoken aloud.",
        "Reply in the same language the user writes in (Arabic or English).",
        "Do not use markdown, emojis or lists - plain speech only.",
    ]
    if mem.get("name"):
        lines.append(f"The user's name is {mem['name']}. Greet them by name.")
    for key, value in mem.items():
        if key not in ("name", "facts") and value:
            lines.append(f"User's {key}: {value}")
    if mem.get("facts"):
        lines.append("Things you remember about the user: " + "; ".join(mem["facts"]))
    return "\n".join(lines)


# ---------------------------------------------------------------- brain
def think(user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    del history[:-MAX_HISTORY]

    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system_prompt()}] + history,
        "stream": False,
        "think": False,  # qwen3 "thinking" off -> faster replies
    }
    print(f"[brain] thinking with {MODEL} ...", flush=True)
    t0 = time.time()
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=BRAIN_TIMEOUT)
        if r.status_code == 404:
            raise BrainError(f"Model '{MODEL}' is not downloaded. In CMD run:  ollama pull {MODEL}")
        r.raise_for_status()
    except BaseException:
        history.pop()  # forget the unanswered question
        raise
    reply = r.json()["message"]["content"]
    print(f"[brain] answered in {time.time() - t0:.1f}s", flush=True)
    # older Ollama versions ignore "think" and leave <think>...</think> in the text
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()

    history.append({"role": "assistant", "content": reply})
    return reply


# ---------------------------------------------------------------- voice
def is_arabic(text: str) -> bool:
    return bool(re.search(r"[؀-ۿ]", text))


def speak(text: str) -> str:
    voice = VOICE_AR if is_arabic(text) else VOICE_EN
    filename = f"{uuid.uuid4().hex}.mp3"
    try:
        save = edge_tts.Communicate(text, voice).save(str(AUDIO_DIR / filename))
        asyncio.run(asyncio.wait_for(save, timeout=VOICE_TIMEOUT))
    except Exception:
        (AUDIO_DIR / filename).unlink(missing_ok=True)
        raise
    # keep the folder small: delete old clips
    clips = sorted(AUDIO_DIR.glob("*.mp3"), key=lambda p: p.stat().st_mtime)
    for old in clips[:-10]:
        old.unlink(missing_ok=True)
    return filename


# ---------------------------------------------------------------- web
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/audio/<name>")
def audio(name):
    return send_from_directory(AUDIO_DIR, name)


@app.get("/api/memory")
def get_memory():
    return jsonify(load_memory())


@app.post("/api/chat")
def chat():
    text = (request.json or {}).get("text", "").strip()
    if not text:
        return jsonify(error="empty message"), 400
    learn_from(text)
    try:
        reply = think(text)
    except requests.ConnectionError:
        return jsonify(error="Ollama is not running. Open the Ollama app or run: ollama serve"), 503
    except requests.Timeout:
        smaller = "qwen3:0.6b" if "1.7b" in MODEL else "qwen3:1.7b"
        return jsonify(error=f"The brain took more than {BRAIN_TIMEOUT}s - this laptop is too slow for "
                             f"'{MODEL}'. In CMD run:  ollama pull {smaller}   then restart Jojo."), 504
    except BrainError as e:
        return jsonify(error=str(e)), 500
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"Brain error: {e}"), 500

    audio_file = None
    try:
        audio_file = speak(reply)
    except Exception as e:  # noqa: BLE001  (edge-tts needs internet; text still works)
        print("voice error:", e)
    return jsonify(reply=reply, audio=f"/audio/{audio_file}" if audio_file else None)


def check_ollama() -> None:
    """Print a clear health report at startup and pick an installed model."""
    global MODEL
    try:
        tags = requests.get(OLLAMA_TAGS, timeout=5).json().get("models", [])
    except requests.RequestException:
        print("!! Ollama is NOT running. Open the Ollama app (or run: ollama serve).")
        return
    names = [m["name"] for m in tags]
    print("Ollama OK. Models on this laptop:", ", ".join(names) or "(none)")
    have = MODEL in names or f"{MODEL}:latest" in names
    if not have:
        qwens = sorted((m for m in tags if m["name"].startswith("qwen3")), key=lambda m: m.get("size", 0))
        if qwens:
            MODEL = qwens[0]["name"]
            print(f"'{os.environ.get('JOJO_MODEL', 'qwen3')}' not found -> using {MODEL}")
        else:
            print(f"!! No qwen3 model yet. In CMD run:  ollama pull qwen3:1.7b")
    print("Brain:", MODEL)


def disable_quick_edit() -> None:
    """On Windows, clicking inside the black window pauses the program (QuickEdit). Turn that off."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-10)
        mode = ctypes.c_uint()
        k.GetConsoleMode(h, ctypes.byref(mode))
        k.SetConsoleMode(h, (mode.value & ~0x40) | 0x80)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    disable_quick_edit()
    check_ollama()
    print("Jojo is awake ->  http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, threaded=True)
