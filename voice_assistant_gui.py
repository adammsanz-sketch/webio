import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import threading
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
WHISPER_MODEL = "small"
TTS_VOICE = "ms-MY-OsmanNeural"
SAMPLE_RATE = 16000
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "Supa-AI/malaysian-llama-3.2-3b-instruct:q3_k_s"
SYSTEM_PROMPT = """Kamu adalah AI assistant yang membantu dalam Bahasa Melayu.
Jawab dengan ringkas dan mesra. 
Panjang jawapan: 1-2 ayat sahaja supaya tak lambat nak dengar.
Gunakan Bahasa Melayu baku (campur English terms: WiFi, CPU, GPU, app, server, API, bug, fix, deploy, config, default, timeout, retry, cache, queue, batch, stream, async, sync, CLI, GUI, SDK, JSON, regex, pipeline, worker, scheduler, orchestrator, load balancer, reverse proxy, container, Kubernetes, Docker, microservice, monolith, CI/CD, Git, branch, merge, commit, push, pull, PR, review, lint, test, build, deploy, rollback, hotfix, feature, bugfix, refactor, tech debt, legacy, migration, schema, index, query, transaction, lock, deadlock, race condition, mutex, semaphore, thread, process, coroutine, event loop, callback, promise, future, async/await, generator, iterator, closure, decorator, metaclass, inheritance, polymorphism, encapsulation, abstraction, interface, abstract class, factory, singleton, observer, strategy, adapter, facade, proxy, decorator, composite, bridge, flyweight, memento, state, command, visitor, template method, chain of responsibility, mediator, interpreter).
Jangan ubah perkataan English teknikal. Terima campur-code (Manglish) sebagai input yang sah."""

# ============================
# MAIN APP
# ============================
class VoiceAssistantApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 Voice AI Assistant - Bahasa Melayu")
        self.root.geometry("700x600")
        self.root.configure(bg="#1a1a2e")
        
        # Load whisper model
        self.whisper_model = None
        self.is_recording = False
        self.audio_frames = []
        self.voice_mode = tk.BooleanVar(value=True)
        
        self.setup_ui()
        self.load_whisper()
    
    def setup_ui(self):
        # Title
        title_frame = tk.Frame(self.root, bg="#16213e", pady=15)
        title_frame.pack(fill=tk.X)
        
        tk.Label(title_frame, text="🤖 VOICE AI ASSISTANT", 
                font=("Segoe UI", 20, "bold"), fg="#e94560", bg="#16213e").pack()
        tk.Label(title_frame, text="Bahasa Melayu | Offline & Free", 
                font=("Segoe UI", 10), fg="#a0a0a0", bg="#16213e").pack()
        
        # Main container
        main_frame = tk.Frame(self.root, bg="#1a1a2e", padx=20, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Status bar
        self.status_var = tk.StringVar(value="⏳ Loading model...")
        status_label = tk.Label(main_frame, textvariable=self.status_var, 
                               font=("Segoe UI", 9), fg="#ffd700", bg="#1a1a2e")
        status_label.pack(anchor=tk.W, pady=(0, 10))
        
        # Record button
        self.record_btn = tk.Button(main_frame, text="🎙️ TEKAN UNTUK CAKAP", 
                                   font=("Segoe UI", 14, "bold"),
                                   bg="#e94560", fg="white",
                                   activebackground="#c81e45", activeforeground="white",
                                   relief=tk.FLAT, padx=30, pady=15,
                                   command=self.toggle_recording,
                                   state=tk.DISABLED)
        self.record_btn.pack(pady=10, fill=tk.X)
        
        # Voice mode toggle
        voice_frame = tk.Frame(main_frame, bg="#1a1a2e")
        voice_frame.pack(fill=tk.X, pady=5)
        
        tk.Checkbutton(voice_frame, text="🔊 Suara AI (TTS)", 
                      variable=self.voice_mode,
                      font=("Segoe UI", 10), fg="#00ff00", bg="#1a1a2e",
                      selectcolor="#16213e", activebackground="#1a1a2e"
                      ).pack(side=tk.LEFT)
        
        # Status indicator
        self.indicator = tk.Label(voice_frame, text="●", font=("Segoe UI", 12), 
                                 fg="#555555", bg="#1a1a2e")
        self.indicator.pack(side=tk.RIGHT)
        tk.Label(voice_frame, text="Status:", font=("Segoe UI", 9), 
                fg="#888888", bg="#1a1a2e").pack(side=tk.RIGHT, padx=(0, 5))
        
        # Chat area
        chat_frame = tk.Frame(main_frame, bg="#1a1a2e")
        chat_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        # You (User)
        tk.Label(chat_frame, text="👤 KAMU:", font=("Segoe UI", 10, "bold"), 
                fg="#00d4ff", bg="#1a1a2e", anchor=tk.W).pack(fill=tk.X)
        
        self.user_text = scrolledtext.ScrolledText(chat_frame, height=4, 
                                                   font=("Segoe UI", 11),
                                                   bg="#0f3460", fg="white",
                                                   insertbackground="white",
                                                   relief=tk.FLAT, wrap=tk.WORD)
        self.user_text.pack(fill=tk.X, pady=(0, 10))
        self.user_text.insert(tk.END, "Tekan butang dan mula bercakap...")
        self.user_text.config(state=tk.DISABLED)
        
        # AI (Assistant)
        tk.Label(chat_frame, text="🤖 AI:", font=("Segoe UI", 10, "bold"), 
                fg="#e94560", bg="#1a1a2e", anchor=tk.W).pack(fill=tk.X)
        
        self.ai_text = scrolledtext.ScrolledText(chat_frame, height=6, 
                                                 font=("Segoe UI", 11),
                                                 bg="#16213e", fg="#00ff00",
                                                 insertbackground="white",
                                                 relief=tk.FLAT, wrap=tk.WORD)
        self.ai_text.pack(fill=tk.X)
        self.ai_text.insert(tk.END, "Jawapan AI akan muncul di sini...")
        self.ai_text.config(state=tk.DISABLED)
        
        # Clear button
        tk.Button(main_frame, text="🗑️ Clear", font=("Segoe UI", 9),
                 bg="#333333", fg="white", relief=tk.FLAT,
                 command=self.clear_chat).pack(pady=(10, 0))
    
    def load_whisper(self):
        """Load whisper model in background"""
        def load():
            try:
                self.whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
                self.status_var.set("✅ Model ready! Tekan butang untuk mula.")
                self.record_btn.config(state=tk.NORMAL)
            except Exception as e:
                self.status_var.set(f"❌ Error loading model: {str(e)}")
        
        threading.Thread(target=load, daemon=True).start()
    
    def toggle_recording(self):
        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()
    
    def start_recording(self):
        self.is_recording = True
        self.audio_frames = []
        self.record_btn.config(text="🔴 TEKAN UNTUK STOP", bg="#ff0000")
        self.indicator.config(fg="#ff0000")
        self.status_var.set("🔴 Sedang rakam... cakap sekarang!")
        
        def callback(indata, frame_count, time_info, status):
            if self.is_recording:
                self.audio_frames.append(indata.copy())
        
        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback)
        self.stream.start()
    
    def stop_recording(self):
        self.is_recording = False
        self.stream.stop()
        self.stream.close()
        
        self.record_btn.config(text="🎙️ TEKAN UNTUK CAKAP", bg="#e94560")
        self.indicator.config(fg="#ffff00")
        self.status_var.set("🔄 Sedang proses...")
        
        if self.audio_frames:
            threading.Thread(target=self.process_audio, daemon=True).start()
        else:
            self.status_var.set("⚠️ Tiada audio dirakam.")
            self.indicator.config(fg="#555555")
    
    def process_audio(self):
        try:
            audio_data = np.concatenate(self.audio_frames, axis=0)
            
            # Save temp wav
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                tmp_path = tmp_file.name
                wav.write(tmp_path, SAMPLE_RATE, audio_data)
            
            # Transcribe
            self.status_var.set("🔄 Transcribing...")
            segments, info = self.whisper_model.transcribe(
                tmp_path,
                language="ms",
                initial_prompt="Eh, aku nak tanya... macam mana nak setup WiFi? Lagipun CPU panas la. Okay, thanks.",
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200)
            )
            user_text = " ".join([segment.text for segment in segments])
            os.unlink(tmp_path)
            
            # Update UI
            self.update_user_text(user_text)
            
            if not user_text.strip():
                self.status_var.set("⚠️ Tiada text dikesan.")
                self.indicator.config(fg="#555555")
                return
            
            # Get AI response
            self.status_var.set("🧠 AI sedang fikir...")
            response = self.ask_ollama(user_text)
            self.update_ai_text(response)
            
            # TTS
            if self.voice_mode.get():
                self.status_var.set("🔊 Playing response...")
                self.speak(response)
            
            self.status_var.set("✅ Selesai! Tekan butang untuk cakap lagi.")
            self.indicator.config(fg="#00ff00")
            
        except Exception as e:
            self.status_var.set(f"❌ Error: {str(e)}")
            self.indicator.config(fg="#ff0000")
    
    def update_user_text(self, text):
        self.user_text.config(state=tk.NORMAL)
        self.user_text.delete(1.0, tk.END)
        self.user_text.insert(tk.END, text)
        self.user_text.config(state=tk.DISABLED)
    
    def update_ai_text(self, text):
        self.ai_text.config(state=tk.NORMAL)
        self.ai_text.delete(1.0, tk.END)
        self.ai_text.insert(tk.END, text)
        self.ai_text.config(state=tk.DISABLED)
    
    def ask_ollama(self, user_text):
        url = f"{OLLAMA_URL}/api/chat"
        data = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text}
            ],
            "stream": False
        }
        
        req = urllib.request.Request(url, data=json.dumps(data).encode(), 
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode())
                return result["message"]["content"]
        except Exception as e:
            return f"Error: {str(e)}"
    
    def speak(self, text):
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
                tmp_path = tmp_file.name
            
            communicate = edge_tts.Communicate(text, TTS_VOICE)
            asyncio.run(communicate.save(tmp_path))
            
            os.system(f'start "" "{tmp_path}"')
            
            import time
            time.sleep(3)
            
            try:
                os.unlink(tmp_path)
            except:
                pass
        except Exception as e:
            print(f"TTS Error: {e}")
    
    def clear_chat(self):
        self.update_user_text("Tekan butang dan mula bercakap...")
        self.update_ai_text("Jawapan AI akan muncul di sini...")
        self.status_var.set("✅ Ready! Tekan butang untuk mula.")

# ============================
# RUN APP
# ============================
if __name__ == "__main__":
    root = tk.Tk()
    app = VoiceAssistantApp(root)
    root.mainloop()
