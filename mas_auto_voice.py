"""
MAS Auto-Voice Pipeline
Watches Hermes Agent (OmniRoute gateway) for text responses,
auto-generates voice replies using MAS Voice (malaysian-parler-tts-mini-v1).

Run alongside Hermes Agent.
"""
import os
import sys
import json
import time
import hashlib
import requests
import threading
from datetime import datetime
from queue import Queue, Empty
from pathlib import Path

# Import the TTS module
from mas_voice import generate_mas_voice, _load_model

# ============================
# CONFIGURATION
# ============================
OMNIRoute_URL = "http://localhost:20128"
OUTPUT_DIR = Path(r"C:\Users\adamm\mas_voice_outputs")
LOG_FILE = OUTPUT_DIR / "voice_queue.log"
POLL_INTERVAL = 2  # seconds between polls
MAX_TEXT_LENGTH = 2000  # skip responses longer than this (likely errors)
MIN_TEXT_LENGTH = 5  # skip very short/empty responses

# ============================
# QUEUE / LOG SYSTEM
# ============================
class VoiceQueue:
    """Simple queue + log to track voiced vs pending responses."""
    
    def __init__(self, log_file):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.queue = Queue()
        self.processed = set()
        self._load_log()
    
    def _load_log(self):
        """Load processed IDs from log file."""
        if self.log_file.exists():
            with open(self.log_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and "|" in line:
                        msg_id = line.split("|")[0]
                        self.processed.add(msg_id)
    
    def _append_log(self, msg_id, status, text_preview, audio_path=""):
        """Append entry to log file."""
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"{msg_id}|{status}|{text_preview[:80]}|{audio_path}\n")
    
    def add(self, msg_id, text):
        """Add a new text to the voice queue."""
        if msg_id in self.processed:
            return False
        self.processed.add(msg_id)
        self.queue.put((msg_id, text))
        return True
    
    def process_next(self):
        """Process next item in queue. Returns (msg_id, text, result) or None."""
        try:
            msg_id, text = self.queue.get_nowait()
        except Empty:
            return None
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_id = msg_id[:16] if msg_id else "unknown"
        filename = OUTPUT_DIR / f"mas_{timestamp}_{safe_id}.wav"
        
        print(f"[VOICE] Generating for msg={safe_id}... ({len(text)} chars)")
        result = generate_mas_voice(text, str(filename))
        
        if result["status"] == "ok":
            self._append_log(msg_id, "DONE", text, str(filename))
            print(f"[VOICE] Done: {filename.name} ({result['duration']:.1f}s audio, {result['gen_time']:.1f}s gen)")
        else:
            self._append_log(msg_id, "FAIL", text)
            print(f"[VOICE] Failed: {result.get('message', 'unknown error')}")
        
        return msg_id, text, result
    
    def pending_count(self):
        return self.queue.qsize()
    
    def get_status(self):
        """Return summary of queue status."""
        return {
            "processed_total": len(self.processed),
            "pending": self.pending_count(),
        }


# ============================
# HERMES AGENT POLLER
# ============================
class HermesWatcher:
    """Polls OmniRoute gateway for new Hermes Agent responses."""
    
    def __init__(self, base_url, voice_queue):
        self.base_url = base_url.rstrip("/")
        self.voice_queue = voice_queue
        self.last_check = datetime.now()
        self.running = False
    
    def _make_id(self, text):
        """Create a deterministic ID from text content."""
        return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    
    def poll_once(self):
        """Poll OmniRoute for new responses."""
        try:
            # Try common OmniRoute/Hermes API endpoints
            endpoints = [
                "/api/messages",
                "/api/conversations",
                "/api/chat/history",
                "/api/v1/messages",
                "/v1/chat/completions",
                "/health",
            ]
            
            for endpoint in endpoints:
                try:
                    resp = requests.get(
                        f"{self.base_url}{endpoint}",
                        timeout=5,
                        headers={"Accept": "application/json"}
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        self._process_response(data)
                        return True
                except requests.exceptions.RequestException:
                    continue
                except json.JSONDecodeError:
                    continue
            
            return False
            
        except Exception as e:
            print(f"[WATCHER] Poll error: {e}")
            return False
    
    def _process_response(self, data):
        """Extract assistant messages from API response and queue them."""
        messages = []
        
        # Handle different response formats
        if isinstance(data, list):
            messages = data
        elif isinstance(data, dict):
            # Try common response structures
            if "messages" in data:
                messages = data["messages"]
            elif "data" in data:
                messages = data["data"] if isinstance(data["data"], list) else [data["data"]]
            elif "choices" in data:
                messages = [c.get("message", c) for c in data["choices"]]
            elif "response" in data:
                messages = [{"role": "assistant", "content": data["response"]}]
            elif "text" in data:
                messages = [{"role": "assistant", "content": data["text"]}]
            elif "content" in data:
                messages = [data]
        
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            
            role = msg.get("role", "").lower()
            content = msg.get("content", "") or msg.get("text", "") or msg.get("message", "")
            
            # Only process assistant responses
            if role in ("assistant", "bot", "ai") and content:
                content = content.strip()
                if len(content) < MIN_TEXT_LENGTH or len(content) > MAX_TEXT_LENGTH:
                    continue
                
                msg_id = self._make_id(content)
                if self.voice_queue.add(msg_id, content):
                    print(f"[WATCHER] New response queued: {content[:60]}...")
    
    def watch_loop(self):
        """Continuous polling loop."""
        self.running = True
        print(f"[WATCHER] Polling {self.base_url} every {POLL_INTERVAL}s...")
        
        while self.running:
            self.poll_once()
            time.sleep(POLL_INTERVAL)
    
    def stop(self):
        self.running = False


# ============================
# MAIN PIPELINE
# ============================
def main():
    print("=" * 60)
    print("MAS Auto-Voice Pipeline")
    print("=" * 60)
    print()
    print(f"  OmniRoute:  {OMNIRoute_URL}")
    print(f"  Output dir: {OUTPUT_DIR}")
    print(f"  Log file:   {LOG_FILE}")
    print()
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Pre-load TTS model (takes ~50s first time)
    print("Pre-loading TTS model (one-time)...")
    _load_model()
    print()
    
    # Initialize queue and watcher
    voice_queue = VoiceQueue(LOG_FILE)
    watcher = HermesWatcher(OMNIRoute_URL, voice_queue)
    
    # Start watcher in background thread
    watcher_thread = threading.Thread(target=watcher.watch_loop, daemon=True)
    watcher_thread.start()
    
    print("[PIPELINE] Running. Press Ctrl+C to stop.")
    print(f"[PIPELINE] Status: {voice_queue.get_status()}")
    print()
    
    try:
        while True:
            # Process queued items
            result = voice_queue.process_next()
            
            # Print status periodically
            status = voice_queue.get_status()
            if status["pending"] > 0:
                print(f"[PIPELINE] Queue: {status['pending']} pending, {status['processed_total']} total")
            
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n[PIPELINE] Shutting down...")
        watcher.stop()
        status = voice_queue.get_status()
        print(f"[PIPELINE] Final status: {status['processed_total']} processed, {status['pending']} remaining")
        print("[PIPELINE] Done.")


# ============================
# MANUAL MODE (test without Hermes)
# ============================
def manual_mode():
    """Manually input text for voice generation."""
    print("=" * 60)
    print("MAS Auto-Voice - Manual Mode")
    print("=" * 60)
    print("Type text and press Enter to generate voice.")
    print("Type 'quit' to exit.\n")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _load_model()
    
    while True:
        text = input("Text> ").strip()
        if text.lower() in ("quit", "exit", "q"):
            break
        if not text:
            continue
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = OUTPUT_DIR / f"manual_{timestamp}.wav"
        
        result = generate_mas_voice(text, str(filename))
        print(f"Result: {result}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "manual":
        manual_mode()
    else:
        main()
