"""M9 AudioSR bandwidth extension to 48 kHz, output trimmed to input length.

usage: audiosr_run.py BUNDLE OUT DIR ...
"""

import gc
import sys
from pathlib import Path

import audiosr
import soundfile as sf
import torch

B, O = Path(sys.argv[1]), Path(sys.argv[2])
m = audiosr.build_model(model_name="speech", device="cuda")
for d in sys.argv[3:]:
    (O / d).mkdir(parents=True, exist_ok=True)
    for w in sorted((B / "wav" / d).glob("*.wav")):
        n = int(sf.info(str(w)).duration * 48000)
        y = audiosr.super_resolution(m, str(w), seed=42, guidance_scale=3.5, ddim_steps=50, latent_t_per_second=12.8)
        sf.write(str(O / d / w.name), y.squeeze()[:n], 48000)
        print(d, w.name, torch.cuda.max_memory_allocated() / 2**30, flush=True)
del m
gc.collect()
