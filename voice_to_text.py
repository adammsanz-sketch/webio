import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import tempfile
import os
from faster_whisper import WhisperModel

# Gunakan model 'small' (466 MB) - better accuracy, still ok for CPU
model = WhisperModel("small", device="cpu", compute_type="int8")

print("=" * 50)
print("VOICE TO TEXT - Bahasa Melayu")
print("=" * 50)
print()
print("Cara guna:")
print("  1. Tekan ENTER untuk mula rakam")
print("  2. Cakap apa yang nak transcribe")
print("  3. Tekan ENTER lagi untuk stop")
print("  4. Teks akan muncul")
print("  5. Taip 'quit' untuk keluar")
print()

SAMPLE_RATE = 16000

while True:
    user_input = input("Tekan ENTER untuk mula rakam (atau 'quit' untuk keluar): ")
    if user_input.lower() == 'quit':
        print("Terima kasih! Bye!")
        break
    
    print("\n🎙️  Sedang rakam... (tekan ENTER untuk stop)")
    
    frames = []
    recording = True
    
    def callback(indata, frame_count, time_info, status):
        if recording:
            frames.append(indata.copy())
    
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
        input()  # Tunggu user tekan ENTER
        recording = False
    
    if not frames:
        print("Tiada audio dirakam.\n")
        continue
    
    audio_data = np.concatenate(frames, axis=0)
    
    # Simpan sebagai WAV sementara
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        tmp_path = tmp_file.name
        wav.write(tmp_path, SAMPLE_RATE, audio_data)
    
    print("🔄  Sedang transcribe...")
    
    # Transcribe
    segments, info = model.transcribe(
        tmp_path,
        language="ms",
        initial_prompt="Eh, aku nak tanya... macam mana nak setup WiFi? Lagipun CPU panas la. Okay, thanks.",
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200)
    )
    
    # Papar result
    print("\n📝 Hasil transkripsi:")
    print("-" * 40)
    for segment in segments:
        print(segment.text)
    print("-" * 40)
    print()
    
    # Hapus file sementara
    os.unlink(tmp_path)
