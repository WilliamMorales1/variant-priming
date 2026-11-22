"""Synthesizes the model sentences with piper voices as full-band ground truth for F2 method scoring."""

import sys
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig

voices_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
texts = sorted({p.read_text().strip() for d in ("corpus/model", "corpus/model_alt") for p in Path(d).glob("*.lab")})
VOICES = (
    ("siwis", "fr_FR-siwis-medium", None),
    ("jessica", "fr_FR-upmc-medium", 0),
    ("pierre", "fr_FR-upmc-medium", 1),
)
for name, onnx, spk in VOICES:
    voice = PiperVoice.load(str(voices_dir / f"{onnx}.onnx"))
    for scale in (0.9, 1.15):
        cfg = SynthesisConfig(speaker_id=spk, length_scale=scale)
        for k, text in enumerate(texts, 1):
            stem = f"{name}_r{int(scale * 100)}_T{k:02d}"
            a = np.concatenate([c.audio_float_array for c in voice.synthesize(text, cfg)])
            with wave.open(str(out / f"{stem}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(voice.config.sample_rate)
                w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())
            (out / f"{stem}.lab").write_text(text + "\n")
print(len(texts), "texts")
