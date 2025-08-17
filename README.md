# VinTAGe: Joint Video and Text Conditioning for Holistic Audio Generation, CVPR 2025

<a href="https://sakshamsingh1.github.io/vintage/"> 🌐 Project Page </a> | <a href="https://arxiv.org/pdf/2412.10768"> 📖 Paper </a> | <a href="https://huggingface.co/datasets/sakshamsingh1/vintage/resolve/main/vintage_bench_data.zip"> 🗄️ VinTAGe-Bench Data </a> 

### New "Howto run"

See `note.md` for actual trial-and-error log.

#### 1. Setup Environment
```bash
conda create -n vintage_aud_gen python=3.10
conda activate vintage_aud_gen
````

#### 2. Install Requirements

```bash
pip install -r requirements.txt
```

⚠️ Dependency notes:

* `torch==2.7.1` required by `torchaudio` and `torchvision`.
* Latest `xformers` (0.0.33+) requires `torch>=2.8`, incompatible.
* Use older `xformers` version (see below).

#### 3. Install Compatible xformers

```bash
# Limit build concurrency
export MAX_JOBS=8

# Install a version compatible with torch 2.7.1
pip install -v --no-build-isolation -U git+https://github.com/facebookresearch/xformers.git@v0.0.29
```

✅ Compiles with GCC 13.3 on Ubuntu 24.04
✅ CUDA must be available during build (`nvidia-smi` works).

#### 4. Fix GLIBC / libstdc++ Error

If you see:

```
OSError: libstdc++.so.6: version `GLIBCXX_3.4.32' not found
```

then install the library inside conda env:

```bash
conda install -c conda-forge libstdcxx-ng
```

This also resolves `xformers CUDA not available`.

#### 5. Run Sampling

```bash
bash scripts/sample.sh
```

If Triton error occurs, patch:

```python
# in affected file
jitted_fn._unsafe_update_src(new_src)
jitted_fn.hash = None
```

(ref: [triton-lang issue #6123](https://github.com/triton-lang/triton/issues/6123))

#### 6. Results

* Validation works.
* Generation works (10s audio takes \~30s to generate).




### 🏠 Prepare environment

Old version (original from fork root)

```bash
conda create -n vintage python=3.10 -y
conda activate vintage

git clone https://github.com/sakshamsingh1/vintage_aud_gen.git
pip install -r requirements.txt
pip install ninja
pip install -v --no-build-isolation -U git+https://github.com/facebookresearch/xformers.git@main
```

### 🚀 Gradio demo
You can launch the Gradio interface for VinTAGe by running the following command:
```
python app.py --share
```

### 🔈 Inference

#### Download Pretrained checkpoint
```bash
wget -P ckpts https://huggingface.co/datasets/sakshamsingh1/vintage/resolve/main/VTComb_0300000.pt
```

#### Run inference
```bash
# video + generated audio is saved in outputs
bash scripts/sample.sh

# Refer scripts/sample.sh to see more examples.
# CUDA_VISIBLE_DEVICES=0 python sample_VT_comb.py ODE \
# --cross-att-vis-text --s-vis 7.5 --s-txt 7.5 \
# --vid-path assets/airplane_vgg.mp4 \
# --text-prompt "An airplane flies overhead" 
```

### 📚 TODO
- [ ] Training and evaluation.
- [x] VinTAGe-Bench data.
- [x] Gradio demo.
- [x] Inference code.

## 🤗 Citation
```
@inproceedings{kushwaha2025vintage,
  title={Vintage: Joint video and text conditioning for holistic audio generation},
  author={Kushwaha, Saksham Singh and Tian, Yapeng},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={13529--13539},
  year={2025}
}
```

The code is based on [SiT](https://github.com/willisma/SiT), [Tango](https://github.com/declare-lab/tango), [TempoTokens](https://github.com/guyyariv/TempoTokens), [FoleyCrafter](https://github.com/open-mmlab/foleycrafter)