import asyncio
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import tempfile
import os
import edge_tts
from faster_whisper import WhisperModel
import json
import urllib.request

# ============================
# CONFIGURATION
# ============================
WHISPER_MODEL = "small"          # tiny (75MB) / base (142MB) / small (466MB) / medium (1.5GB) / large-v3 (3GB)
TTS_VOICE = "ms-MY-OsmanNeural"  # Suara Melayu lelaki
# Other Malay voices: ms-MY-YasminNeural (perempuan)
SAMPLE_RATE = 16000

# Ollama config (LOCAL - tak perlu internet)
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "Supa-AI/malaysian-llama-3.2-3b-instruct:q3_k_s"  # Model Malay

# ============================
# LOAD WHISPER MODEL
# ============================
print("🔄 Loading Whisper model...")
whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
print("✅ Whisper ready!")

# System prompt untuk AI (Bahasa Melayu)
SYSTEM_PROMPT = """Kamu adalah AI assistant yang membantu dalam Bahasa Melayu.
Jawab dengan ringkas dan mesra. 
Panjang jawapan: 1-2 ayat sahaja supaya tak lambat nak dengar.
Gunakan Bahasa Melayu baku (campur English terms: WiFi, CPU, GPU, app, server, API, bug, fix, deploy, config, default, timeout, retry, cache, queue, batch, stream, async, sync, CLI, GUI, SDK, JSON, regex, pipeline, worker, scheduler, orchestrator, load balancer, reverse proxy, container, Kubernetes, Docker, microservice, monolith, CI/CD, Git, branch, merge, commit, push, pull, PR, review, lint, test, build, deploy, rollback, hotfix, feature, bugfix, refactor, tech debt, legacy, migration, schema, index, query, transaction, lock, deadlock, race condition, mutex, semaphore, thread, process, coroutine, event loop, callback, promise, future, async/await, generator, iterator, closure, decorator, metaclass, inheritance, polymorphism, encapsulation, abstraction, interface, abstract class, factory, singleton, observer, strategy, adapter, facade, proxy, decorator, composite, bridge, flyweight, memento, state, command, visitor, template method, chain of responsibility, mediator, interpreter).
Jangan ubah perkataan English teknikal. Terima campur-code (Manglish) sebagai input yang sah."""

# ============================
# FUNCTIONS
# ============================

def record_audio():
    """Rakam audio dari microphone"""
    print("\n🎙️  Tekan ENTER untuk mula rakam...")
    input()
    print("🔴 Sedang rakam... (tekan ENTER untuk stop)")
    
    frames = []
    recording = True
    
    def callback(indata, frame_count, time_info, status):
        if recording:
            frames.append(indata.copy())
    
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        input()
        recording = False
    
    if not frames:
        return None
    
    return np.concatenate(frames, axis=0)

def transcribe(audio_data):
    """Transcribe audio ke text"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_path = tmp_file.name
        wav.write(tmp_path, SAMPLE_RATE, audio_data)
    
    segments, info = whisper_model.transcribe(
        tmp_path,
        language="ms",
        initial_prompt="Eh, aku nak tanya... macam mana nak setup WiFi? Lagipun CPU panas la. Okay, thanks.",
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200)
    )
    text = " ".join([segment.text for segment in segments])
    
    os.unlink(tmp_path)
    return text.strip()

def ask_ollama(user_text):
    """Hantar soalan ke Ollama local (MALAY MODEL)"""
    url = f"{OLLAMA_URL}/api/chat"
    data = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text}
        ],
        "stream": False
    }
    
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode())
            return result["message"]["content"]
    except Exception as e:
        return f"Error: {str(e)}. Pastikan Ollama running dan model dah download!"

async def text_to_speech(text):
    """Convert text ke suara dan play"""
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
        tmp_path = tmp_file.name
    
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    await communicate.save(tmp_path)
    
    # Play audio (gunakan player bawaan Windows)
    os.system(f'start "" "{tmp_path}"')
    
    # Tunggu seketika supaya audio sempat play
    await asyncio.sleep(3)
    
    # Hapus file sementara
    try:
        os.unlink(tmp_path)
    except:
        pass

def speak(text):
    """Sync wrapper untuk text_to_speech"""
    asyncio.run(text_to_speech(text))

# ============================
# MAIN LOOP
# ============================
def main():
    print()
    print("=" * 50)
    print("🤖 VOICE AI ASSISTANT - Bahasa Melayu")
    print("=" * 50)
    print()
    print(f"📝 STT  : Whisper ({WHISPER_MODEL})")
    print(f"🧠 LLM  : Ollama ({OLLAMA_MODEL})")
    print(f"🔊 TTS  : Edge TTS ({TTS_VOICE})")
    print()
    print("Cara guna:")
    print("  • Tekan ENTER → cakap → tekan ENTER")
    print("  • AI akan jawab dengan suara (Bahasa Melayu)")
    print("  • Taip 'quit' untuk keluar")
    print("  • Taip 'text' untuk mode text sahaja (tanpa suara)")
    print()
    print("⚠️  Pastikan Ollama running sebelum start!")
    print("    Buka Ollama app atau run: ollama serve")
    print()
    
    voice_mode = True
    
    while True:
        user_input = input("Tekan ENTER untuk cakap (atau 'quit'/'text'): ")
        
        if user_input.lower() == 'quit':
            print("👋 Bye!")
            break
        
        if user_input.lower() == 'text':
            voice_mode = not voice_mode
            print(f"🔊 Voice mode: {'ON' if voice_mode else 'OFF'}")
            continue
        
        # Rakam audio
        audio = record_audio()
        if audio is None:
            print("⚠️  Tiada audio dirakam.\n")
            continue
        
        # Transcribe
        print("🔄 Transcribing...")
        user_text = transcribe(audio)
        print(f"📝 Kamu: {user_text}")
        
        if not user_text:
            continue
        
        # Dapatkan jawapan AI
        print("🧠 AI sedang fikir...")
        response = ask_ollama(user_text)
        print(f"🤖 AI: {response}")
        
        # TTS
        if voice_mode:
            print("🔊 Playing response...")
            speak(response)
        
        print()

if __name__ == "__main__":
    main()
