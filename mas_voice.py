"""
MAS Voice - Malaysian Parler TTS with Ayu voice
Uses mesolitica/malaysian-parler-tts-mini-v1 on CPU
"""
import torch
import soundfile as sf
import time
import os
import re
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

# ============================
# CONFIGURATION
# ============================
MODEL_ID = "mesolitica/malaysian-parler-tts-mini-v1"
SPEAKER_DESCRIPTION = "Ayu speaking in a clear, natural, friendly Malay tone"
SAMPLE_RATE = 44100
CHUNK_MAX_CHARS = 200  # Max chars per chunk for CPU-friendly inference

# ============================
# MODEL LOADER (singleton - load once, reuse)
# ============================
_model = None
_tokenizer = None

def _load_model():
    """Load model once into memory (slow on CPU, so keep it alive)."""
    global _model, _tokenizer
    if _model is None:
        print("Loading Parler TTS model...")
        start = time.time()
        _model = ParlerTTSForConditionalGeneration.from_pretrained(
            MODEL_ID, torch_dtype=torch.float32
        ).to("cpu")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        print(f"Model loaded in {time.time() - start:.1f}s")
    return _model, _tokenizer

# ============================
# TEXT CHUNKING
# ============================
def _chunk_text(text, max_chars=CHUNK_MAX_CHARS):
    """
    Split text into sentence-bounded chunks for CPU-friendly inference.
    Respects sentence boundaries (., !, ?, ;) and keeps chunks under max_chars.
    """
    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?;])\s+', text.strip())
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= max_chars:
            current_chunk = (current_chunk + " " + sentence).strip()
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # If single sentence is too long, split on commas
            if len(sentence) > max_chars:
                sub_parts = re.split(r'(?<=,)\s+', sentence)
                sub_chunk = ""
                for part in sub_parts:
                    if len(sub_chunk) + len(part) + 1 <= max_chars:
                        sub_chunk = (sub_chunk + " " + part).strip()
                    else:
                        if sub_chunk:
                            chunks.append(sub_chunk)
                        sub_chunk = part
                if sub_chunk:
                    current_chunk = sub_chunk
                else:
                    current_chunk = ""
            else:
                current_chunk = sentence
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks if chunks else [text]

# ============================
# CORE TTS FUNCTION
# ============================
def generate_mas_voice(text, output_filename="output.wav"):
    """
    Generate speech audio from text using Malaysian Parler TTS (Ayu voice).
    
    Args:
        text: Input text (Malay or Manglish)
        output_filename: Path to save the .wav file
        
    Returns:
        dict with status, duration, chunks processed, output path
    """
    model, tokenizer = _load_model()
    
    # Clean text
    text = text.strip()
    if not text:
        return {"status": "error", "message": "Empty text", "duration": 0}
    
    # Chunk long text for CPU
    chunks = _chunk_text(text)
    
    all_audio = []
    total_gen_time = 0
    
    for i, chunk in enumerate(chunks):
        prompt_inputs = tokenizer(SPEAKER_DESCRIPTION, return_tensors="pt").to("cpu")
        inputs = tokenizer(chunk, return_tensors="pt").to("cpu")
        
        start = time.time()
        with torch.no_grad():
            output = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                prompt_input_ids=prompt_inputs["input_ids"],
                prompt_attention_mask=prompt_inputs["attention_mask"],
                do_sample=True,
                temperature=1.0,
                top_k=50,
                top_p=0.95,
                max_new_tokens=2000,
            )
        gen_time = time.time() - start
        total_gen_time += gen_time
        
        audio_chunk = output.squeeze().cpu().numpy()
        all_audio.append(audio_chunk)
        
        if len(chunks) > 1:
            print(f"  Chunk {i+1}/{len(chunks)}: {len(chunk)} chars -> {len(audio_chunk)/SAMPLE_RATE:.1f}s audio ({gen_time:.1f}s gen)")
    
    # Concatenate all audio chunks
    import numpy as np
    final_audio = np.concatenate(all_audio, axis=0)
    duration = len(final_audio) / SAMPLE_RATE
    
    # Save
    os.makedirs(os.path.dirname(output_filename) if os.path.dirname(output_filename) else ".", exist_ok=True)
    sf.write(output_filename, final_audio, SAMPLE_RATE)
    
    return {
        "status": "ok",
        "duration": duration,
        "gen_time": total_gen_time,
        "chunks": len(chunks),
        "output": output_filename,
    }


# ============================
# STANDALONE TEST
# ============================
if __name__ == "__main__":
    test_texts = [
        "Hai, apa khabar?",
        "Saya Ayu, AI assistant anda. Hari ini saya akan bantu awak dengan soalan tentang komputer dan WiFi. Jangan risik, semua mudah saja.",
    ]
    
    for i, text in enumerate(test_texts):
        print(f"\n--- Test {i+1}: \"{text[:50]}...\" ---")
        result = generate_mas_voice(text, f"test_mas_voice_{i+1}.wav")
        print(f"Result: {result}")
