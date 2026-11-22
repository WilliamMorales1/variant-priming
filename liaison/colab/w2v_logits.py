"""w2v_logits.py runs wav2vec2 espeak phoneme CTC on every wav under IN_DIR and saves frame log-posteriors to OUT_NPZ.

usage: w2v_logits.py IN_DIR OUT_NPZ
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
# Phoneme tokenizer needs phonemizer + espeak; only the id->symbol table is used, so read vocab.json directly.
fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
v2i = json.loads(Path(hf_hub_download(MODEL, "vocab.json")).read_text())
vocab = [k for k, _ in sorted(v2i.items(), key=lambda kv: kv[1])]
net = Wav2Vec2ForCTC.from_pretrained(MODEL).eval().to("cuda" if torch.cuda.is_available() else "cpu")
out = {}
for w in sorted(Path(sys.argv[1]).rglob("*.wav")):
    x, sr = sf.read(w, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype("float32")
    inp = fe(x, sampling_rate=16000, return_tensors="pt").input_values.to(net.device)
    with torch.no_grad():
        lp = torch.log_softmax(net(inp).logits[0], -1).cpu().numpy()
    key = f"{w.parent.name}/{w.stem}"
    out[key] = lp.astype("float16")
    print(key, lp.shape, " ".join(vocab[i] for i in lp.argmax(-1) if vocab[i] != "<pad>"), flush=True)
np.savez_compressed(sys.argv[2], vocab=json.dumps(vocab), **out)
