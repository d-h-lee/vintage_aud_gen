# How to run. 

Log to make it run.

## Installation issue

Default following creates the following issue:

```
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
torchaudio 2.7.1 requires torch==2.7.1, but you have torch 2.8.0 which is incompatible.
torchvision 0.22.1 requires torch==2.7.1, but you have torch 2.8.0 which is incompatible.
```

## Runtime

```
(vintage_aud_gen) dhl@dhlbox2:~/shinae/vintage_aud_gen$ bash scripts/sample.sh
Traceback (most recent call last):
  File "/home/dhl/shinae/vintage_aud_gen/sample_VT_comb.py", line 10, in <module>
    from download import find_model
  File "/home/dhl/shinae/vintage_aud_gen/download.py", line 7, in <module>
    from torchvision.datasets.utils import download_url
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torchvision/__init__.py", line 10, in <module>
    from torchvision import _meta_registrations, datasets, io, models, ops, transforms, utils  # usort:skip
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torchvision/_meta_registrations.py", line 164, in <module>
    def meta_nms(dets, scores, iou_threshold):
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torch/library.py", line 1069, in register
    use_lib._register_fake(
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torch/library.py", line 219, in _register_fake
    handle = entry.fake_impl.register(
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torch/_library/fake_impl.py", line 50, in register
    if torch._C._dispatch_has_kernel_for_dispatch_key(self.qualname, "Meta"):
RuntimeError: operator torchvision::nms does not exist
```

Previous `requires torch==2.7.1,` issue is related, so rolled back with `pip install -r requirements.txt`.

Now got an error:

```
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
xformers 0.0.33+5d4b92a.d20250817 requires torch>=2.8, but you have torch 2.7.1 which is incompatible.
```

This means, `pip install -v --no-build-isolation -U git+https://github.com/facebookresearch/xformers.git@main` is newer than what was used back then.

### Search for right xformers version

- VinTAGe code commit is around March 2, 2025
- xformers v0.0.29 (Dec 2024) binary runs on torch 2.5.1
- xformers v0.0.30 (Jun 2025) binary runs on torch 2.7.1
- But VinTAGe requires code-level pip install from xformers, so let's try 0.0.29

`pip install -v --no-build-isolation -U git+https://github.com/facebookresearch/xformers.git@v0.0.29`

### Ninja OOM-ing machine

Limited the max concurrency by `export MAX_JOBS=8` and then compiled.

### xformers CUDA not available

```
WARNING[XFORMERS]: xFormers can't load C++/CUDA extensions. xFormers was built for:
    PyTorch 2.7.1+cu126 with CUDA None (you have 2.7.1+cu126)
    Python  3.10.18 (you have 3.10.18)
  Please reinstall xformers (see https://github.com/facebookresearch/xformers#installing-xformers)
  Memory-efficient attention, SwiGLU, sparse and more won't be available.
  Set XFORMERS_MORE_DETAILS=1 for more details
```

My bad. CUDA was not there when building xformers? 

nvidia-smi is running, but minor error:

```
  /home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torch/utils/cpp_extension.py:480: UserWarning: The detected CUDA version (12.0) has a minor version mismatch with the version that was used to compile PyTorch (12.6). Most likely this shouldn't be a problem.
    warnings.warn(CUDA_MISMATCH_WARN.format(cuda_str_version, torch.version.cuda))
  /home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torch/utils/cpp_extension.py:490: UserWarning: There are no g++ version bounds defined for CUDA version 12.0
    warnings.warn(f'There are no {compiler_name} version bounds defined for CUDA version {cuda_str_version}')
```

I set CUDA to 12.6. Driver supports up to CUDA 12.8. Retrying

```
export MAX_JOBS=8
pip install -v --no-build-isolation -U git+https://github.com/facebookresearch/xformers.git@v0.0.29
```

Now it compiles! (with gcc 13.3 which is default of Ubuntu 24.04)


### Another error



- See https://github.com/unslothai/unsloth/issues/1856#issuecomment-2704696518
- Specifically, https://github.com/triton-lang/triton/issues/6123#issuecomment-2832451456

```
    # jitted_fn.src = new_src # see https://github.com/triton-lang/triton/issues/6123#issuecomment-2832451456
    jitted_fn._unsafe_update_src(new_src) 
    jitted_fn.hash = None
```


### GLIBC error?

```
dhl@dhlbox2:~/shinae/vintage_aud_gen$ bash scripts/sample.sh
WARNING[XFORMERS]: xFormers can't load C++/CUDA extensions. xFormers was built for:
    PyTorch 2.7.1+cu126 with CUDA 1206 (you have 2.7.1+cu126)
    Python  3.10.18 (you have 3.10.18)
  Please reinstall xformers (see https://github.com/facebookresearch/xformers#installing-xformers)
  Memory-efficient attention, SwiGLU, sparse and more won't be available.
Traceback (most recent call last):
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/xformers/_cpp_lib.py", line 132, in _register_extensions
    torch.ops.load_library(ext_specs.origin)
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/torch/_ops.py", line 1392, in load_library
    ctypes.CDLL(path)
  File "/home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/ctypes/__init__.py", line 374, in __init__
    self._handle = _dlopen(self._name, mode)
OSError: /home/dhl/miniconda3/envs/vintage_aud_gen/bin/../lib/libstdc++.so.6: version `GLIBCXX_3.4.32' not found (required by /home/dhl/miniconda3/envs/vintage_aud_gen/lib/python3.10/site-packages/xformers/_C.so)
```

- LD_LIBRARY_PATH does not point to already installed GLIBC++ so.
- solved by `conda install -c conda-forge libstdcxx-ng` (installs glibc++ for conda environment)
- this also solved CUDA not found issue...

## Runs! Results

- validation runs well
- 10 second wave generation takes 30+ seconds.