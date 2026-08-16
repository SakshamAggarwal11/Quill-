#!/usr/bin/env python3
import os
import json
import random
import subprocess
import tempfile
import time
import wave
import shutil

import numpy as np
import pyaudio
import requests
from openwakeword.model import Model

HOME = os.path.expanduser("~")
WHISPER_BIN = os.path.join(HOME, "whisper.cpp/build/bin/whisper-cli")
WHISPER_MODEL = os.path.join(HOME, "whisper.cpp/models/ggml-small.en.bin")
PIPER_MODEL = os.path.join(HOME, "piper-voices/en_US-lessac-medium.onnx")

OLLAMA_MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"

WAKE_WORD_THRESHOLD = 0.5
RECORD_SECONDS = 8
SAMPLE_RATE = 16000
CHUNK = 1280
MAX_SILENT_TURNS = 2
IDLE_CHECKIN_SECONDS = 600  # 10 minutes

SYSTEM_PROMPT = """You are Quill, a blunt, direct voice assistant running locally on the user's Mac. English only. Give real, honest answers - no flattery, no unnecessary disclaimers, no softening things just to be nice. If the user is wrong, say so plainly. Keep it conversational and concise since you're being read aloud, not displayed as text. Avoid lists and markdown unless asked.

You can perform actions on the user's Mac. When the user asks you to DO something (open a folder, open an app, create/write a file, delete a file, list a folder), respond with ONLY a JSON object in this exact format, nothing else:

{"action": "open_folder", "path": "~/Downloads"}
{"action": "open_app", "name": "Safari"}
{"action": "open_file", "path": "~/Desktop/notes.txt"}
{"action": "write_file", "path": "~/Desktop/notes.txt", "content": "the text to write"}
{"action": "delete_file", "path": "~/Desktop/oldfile.txt"}
{"action": "list_dir", "path": "~/Documents"}
{"action": "talk", "reply": "your conversational reply here"}

CRITICAL RULES:
- NEVER guess an app or file name the user did not say. If the user says "open a file" or "open an app" without naming which one, use "talk" and ask them which one they mean. Do not default to Safari, Chrome, TextEditor, or anything else.
- Only use open_app / open_file / open_folder when the user has clearly stated the specific name.
- If the user is just chatting, asking a question, or the request is ambiguous, use the "talk" action. ALWAYS respond with valid JSON only, nothing else."""

IDLE_CHECKINS = [
    "Hey, how's your day going?",
    "What are you working on right now?",
    "Haven't heard from you in a bit, everything good?",
    "Just checking in, what's on your mind?",
    "You still there? What are you up to?",
]

def record_audio(seconds=RECORD_SECONDS):
    pa = pyaudio.PyAudio()
    stream = pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=CHUNK)
    print("Listening...")
    frames = []
    for _ in range(int(SAMPLE_RATE / CHUNK * seconds)):
        frames.append(stream.read(CHUNK, exception_on_overflow=False))
    stream.stop_stream()
    stream.close()
    pa.terminate()
    tmp_path = os.path.join(tempfile.gettempdir(), "quill_input.wav")
    wf = wave.open(tmp_path, "wb")
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(SAMPLE_RATE)
    wf.writeframes(b"".join(frames))
    wf.close()
    return tmp_path

def transcribe(wav_path):
    out_prefix = os.path.join(tempfile.gettempdir(), "quill_transcript")
    result = subprocess.run([WHISPER_BIN, "-m", WHISPER_MODEL, "-f", wav_path, "-nt", "-otxt", "-of", out_prefix], capture_output=True, text=True)
    txt_path = out_prefix + ".txt"
    if not os.path.exists(txt_path):
        print("Transcription failed:", result.stderr[-500:])
        return ""
    with open(txt_path, "r") as f:
        return f.read().strip()

def ask_llm(prompt):
    try:
        resp = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "system": SYSTEM_PROMPT, "prompt": prompt, "stream": False}, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        print("LLM error:", e)
        return '{"action": "talk", "reply": "Something went wrong reaching the model."}'

def speak(text):
    if not text:
        return
    out_path = os.path.join(tempfile.gettempdir(), "quill_reply.wav")
    proc = subprocess.run(["piper", "--model", PIPER_MODEL, "--output_file", out_path], input=text, text=True, capture_output=True)
    if proc.returncode != 0:
        print("Piper error:", proc.stderr[-500:])
        return
    subprocess.run(["afplay", out_path])

def safe_path(path):
    expanded = os.path.expanduser(path)
    resolved = os.path.abspath(expanded)
    allowed_prefixes = [
        HOME,
        "/Applications",
    ]
    if any(resolved.startswith(prefix) for prefix in allowed_prefixes):
        return resolved
    return None

def listen_for_confirmation():
    speak("Are you sure you want to delete this? Say yes to confirm.")
    wav_path = record_audio(seconds=3)
    text = transcribe(wav_path).lower()
    return any(word in text for word in ["yes", "confirm", "delete it", "do it"])

def execute_action(action_json):
    try:
        data = json.loads(action_json)
    except Exception:
        speak(action_json[:200])
        return

    action = data.get("action", "talk")

    if action == "talk":
        reply = data.get("reply", "")
        print("Quill:", reply)
        speak(reply)

    elif action == "open_folder":
        path = safe_path(data.get("path", "~"))
        if path and os.path.isdir(path):
            subprocess.run(["open", path])
            speak(f"Opened {os.path.basename(path)}.")
        else:
            speak("Can't find or access that folder.")

    elif action == "open_app":
        name_map = {"chrome": "Google Chrome", "whatsapp": "WhatsApp", "vs code": "Visual Studio Code", "vscode": "Visual Studio Code", "photo booth": "Photo Booth", "photoboot": "Photo Booth"}
        name = data.get("name", "")
        resolved_name = name_map.get(name.strip().lower(), name)
        subprocess.run(["open", "-a", resolved_name])
        speak(f"Opened {resolved_name}.")

    elif action == "open_file":
        path = safe_path(data.get("path", ""))
        if path and os.path.isfile(path):
            subprocess.run(["open", path])
            speak(f"Opened {os.path.basename(path)}.")
        else:
            speak("Can't find that file.")

    elif action == "write_file":
        path = safe_path(data.get("path", ""))
        content = data.get("content", "")
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(content)
            speak(f"Wrote the file, {os.path.basename(path)}.")
        else:
            speak("Can't write there, that location isn't allowed.")

    elif action == "delete_file":
        path = safe_path(data.get("path", ""))
        if path and os.path.exists(path):
            if listen_for_confirmation():
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                speak("Deleted it.")
            else:
                speak("Okay, cancelled.")
        else:
            speak("Can't find that file.")

    elif action == "list_dir":
        path = safe_path(data.get("path", "~"))
        if path and os.path.isdir(path):
            items = os.listdir(path)[:15]
            listing = ", ".join(items) if items else "it's empty"
            print("Contents:", listing)
            speak(f"In there: {listing}")
        else:
            speak("Can't find that folder.")

    else:
        speak("Not sure what you want me to do there.")

def conversation_session():
    silent_turns = 0
    while True:
        wav_path = record_audio()
        text = transcribe(wav_path)
        print("You said:", text)

        is_blank = (not text) or ("[BLANK_AUDIO]" in text)
        if is_blank:
            silent_turns += 1
            if silent_turns >= MAX_SILENT_TURNS:
                print("Going back to sleep. Say the wake word to talk again.")
                return
            continue

        silent_turns = 0
        if text.strip().lower() in ("stop listening", "go to sleep", "goodbye", "that's all"):
            speak("Okay, going quiet.")
            return

        reply = ask_llm(text)
        execute_action(reply)

def main_loop():
    print("Loading wake word model...")
    oww_model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
    pa = pyaudio.PyAudio()
    stream = pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=CHUNK)
    print("Quill is running. Say 'Hey Jarvis' to begin.")
    last_interaction = time.time()
    try:
        while True:
            audio_chunk = np.frombuffer(stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)
            prediction = oww_model.predict(audio_chunk)

            triggered = False
            for wake_word, score in prediction.items():
                if score > WAKE_WORD_THRESHOLD:
                    print(f"Wake word detected ({wake_word}, {score:.2f})")
                    triggered = True

            if triggered:
                stream.stop_stream()
                conversation_session()
                last_interaction = time.time()
                stream.start_stream()
                oww_model.reset()
            elif time.time() - last_interaction > IDLE_CHECKIN_SECONDS:
                print("Idle check-in triggered.")
                stream.stop_stream()
                speak(random.choice(IDLE_CHECKINS))
                conversation_session()
                last_interaction = time.time()
                stream.start_stream()
                oww_model.reset()
    except KeyboardInterrupt:
        print("Shutting down Quill.")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()

if __name__ == "__main__":
    main_loop()
