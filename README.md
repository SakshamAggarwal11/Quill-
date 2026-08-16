# Quill

A local, offline voice assistant for macOS (Apple Silicon), inspired by Jarvis.

## Pipeline
Wake word (OpenWakeWord) → Speech-to-text (whisper.cpp) → LLM reasoning (Ollama) → Text-to-speech (Piper)

## Features
- Fully offline, no cloud APIs
- Wake word activation ("Hey Jarvis")
- Multi-turn conversation without repeating the wake word
- Can open apps/folders/files, write and delete files (with voice confirmation before deletes)
- Idle check-ins if left running quietly

## Setup

1. Install dependencies:
   \`\`\`bash
   brew install ollama cmake portaudio
   ollama pull llama3.2
   \`\`\`

2. Build whisper.cpp:
   \`\`\`bash
   git clone https://github.com/ggml-org/whisper.cpp.git
   cd whisper.cpp
   cmake -B build -DWHISPER_METAL=ON
   cmake --build build --config Release
   bash ./models/download-ggml-model.sh small.en
   \`\`\`

3. Set up Piper TTS voice:
   \`\`\`bash
   mkdir -p ~/piper-voices && cd ~/piper-voices
   curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
   curl -LO https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json
   \`\`\`

4. Create a Python venv and install requirements:
   \`\`\`bash
   python3 -m venv ~/quill-env
   source ~/quill-env/bin/activate
   pip install -r requirements.txt
   pip install piper-tts
   \`\`\`

5. Run:
   \`\`\`bash
   python3 quill.py
   \`\`\`

## Notes
- Requires ~16GB RAM minimum for the default LLM (llama3.2).
- File operations are restricted to your home directory and /Applications for safety.
- Deletes always ask for voice confirmation first.
