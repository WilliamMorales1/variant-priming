#!/bin/bash
# M6-M9 on a Colab VM. Input /content/bundle/{wav/<dir>/*.wav,tokens.csv}; output /content/out.
# Each step logs to /content/out/logs/<step>.log and writes <step>.exit; a failing step does not stop the rest.
# usage: run_nn.sh [STEP ...]   (default all)
set -u
B=/content/bundle; O=/content/out; S=/content/f2colab
mkdir -p $O/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset UV_SYSTEM_PYTHON UV_BREAK_SYSTEM_PACKAGES  # Colab sets these; they redirect venv installs to system python
ORIG="syn_original model model_alt"
STEPS="${*:-setup m6 m7 venv_dn m8_dfn m8_demucs venv_sr m9_audiosr}"

step() {  # name, command
  [[ " $STEPS " == *" $1 "* ]] || return 0
  echo "== $1 $(date +%T)" >> $O/logs/progress
  (eval "$2") > $O/logs/$1.log 2>&1; echo $? > $O/logs/$1.exit
  echo "   exit $(cat $O/logs/$1.exit) $(date +%T)" >> $O/logs/progress
}

step setup 'apt-get -qq install -y sox >/dev/null && pip -q install uv && cd /content && git clone -q --depth 1 https://github.com/MLSpeech/DeepFormants && git clone -q --depth 1 https://github.com/MLSpeech/FormantsTracker && uv pip install --system -q hydra-core boltons'

step m6 "cd /content/DeepFormants && python $S/deepformants.py $B $O/m6"

step m7 'cd /content/FormantsTracker && for d in $(ls $B/wav); do python main.py test_dir=$B/wav/$d predictions_dir=$O/m7/$d || exit 1; done'

# Denoisers need torch 2.0 era wheels (DeepFilterNet imports removed torchaudio APIs).
VDN=/content/vdn/bin/python
step venv_dn "uv venv -q --clear -p 3.10 /content/vdn && uv pip install -q -p $VDN torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118 && uv pip install -q -p $VDN deepfilternet denoiser 'numpy<2' soundfile"

step m8_dfn 'for d in $ORIG; do mkdir -p $O/m8_dfn/$d && env -u PYTORCH_CUDA_ALLOC_CONF /content/vdn/bin/deepFilter -o $O/m8_dfn/$d $B/wav/$d/*.wav || exit 1; done'

step m8_demucs 'for d in $ORIG; do env -u PYTORCH_CUDA_ALLOC_CONF $VDN -m denoiser.enhance --dns64 --device cuda --noisy_dir $B/wav/$d --out_dir $O/m8_demucs/$d || exit 1; done'

VSR=/content/vsr/bin/python
step venv_sr "uv venv -q --clear -p 3.10 /content/vsr && uv pip install -q -p $VSR torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118 && uv pip install -q -p $VSR audiosr==0.0.7 soundfile matplotlib 'setuptools<70' && uv pip install -q -p $VSR --reinstall torch==2.0.1 torchaudio==2.0.2 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118 && uv pip install -q -p $VSR 'numpy<1.24'"  # librosa 0.9 uses np.float

step m9_audiosr "env -u PYTORCH_CUDA_ALLOC_CONF -u MPLBACKEND $VSR $S/audiosr_run.py $B $O/m9_audiosr $ORIG"  # audiosr pins old torch

echo "DONE $STEPS" >> $O/logs/progress
