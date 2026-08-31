# Jetson Orin Nano setup notes

Reference notes for reproducing the software environment used for the
measurements. Versions are as reported by the tools on the benchmark board.

## Flashing

- Initial setup guide: https://www.jetson-ai-lab.com/initial_setup_jon.html
- If JetPack is not detected after flashing:
  https://forums.developer.nvidia.com/t/jetpack-not-detected-or-missing-on-jetson-orin-nano/263150

Check the installed JetPack version with:

    sudo apt-cache show nvidia-jetpack

CUDA version was confirmed as 12.6 via `jtop` and `nvidia-smi`.

## PyTorch

The stock PyPI wheel does not work on Jetson. Use the NVIDIA aarch64 build.

Note on the wheel path: the URL below points at NVIDIA's `jp/v61` directory,
built for JetPack 6.1, while the benchmark board runs JetPack 6.2.1. This is
deliberate and not a version mismatch. JetPack 6.1 (Jetson Linux 36.4) and
JetPack 6.2.x (Jetson Linux 36.4.3 and later) both ship CUDA 12.6 on an
Ubuntu 22.04 / Python 3.10 root filesystem, so the `cp310` aarch64 wheel built
against CUDA 12.6 installs and runs unchanged on 6.2.1. Confirm the installed
JetPack with `sudo apt-cache show nvidia-jetpack` and CUDA with `nvcc --version`
before assuming a different wheel is needed.


    export TORCH_INSTALL=https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
    python3 -m pip install --upgrade pip
    python3 -m pip install numpy==1.26.1
    python3 -m pip install --no-cache $TORCH_INSTALL

References:
- https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html
- https://forums.developer.nvidia.com/t/torch-2-5-0-installation-on-jetson-orin-with-jetpack-6-1-is-not-a-supported-wheel-on-this-platform/316196/2

## cuSparseLT

Required by the PyTorch build:
https://developer.nvidia.com/cusparselt-downloads?target_os=Linux&target_arch=aarch64-jetson&Compilation=Native&Distribution=Ubuntu&target_version=22.04&target_type=deb_local

## Power and clocks

Benchmarks run in MAXN SUPER power mode. Batch-scaling and Nsight Compute
measurements additionally pin the GPU clocks with `jetson_clocks`;
`sb_profile_run.py` verifies this and refuses to run otherwise.
