# BLACKFURY Inkling 2 Mini on TensorFold

This profile builds the BLACKFURY v1.0.1 CUDA engine and its two grouped FFN schedules from source for Windows x64 and the RTX 5090. TensorFold handles tokenization, serving and lane scheduling. The profile loads the original mixed NVFP4/MXFP8 checkpoint, uses FP8 KV and verifies DFlash2 proposals with the target. ByteHinge handles the embedding representation.

## Build

Use an x64 Visual Studio developer shell, Zig 0.17.0 and an NVIDIA CUDA toolkit with cuBLAS. Set `CUTLASS_ROOT` to the checkout of NVIDIA CUTLASS at `0b55a2f691d69981583568fd9eb69687b1f0de8a`. The comparison used CUDA 13.4.3 for upstream kernels and CUDA 13.3 for the BLACKFURY module. Point `BLACKFURY_NVCC` at the latter compiler if the toolkits differ.

```powershell
if (-not $env:BLACKFURY_NVCC) { $env:BLACKFURY_NVCC = Join-Path $env:CUDA_PATH "bin/nvcc.exe" }
zig build native -Dsm=120 -Dstrip=true "-Dnvcc=$env:CUDA_PATH\bin\nvcc.exe" "-Dinkling-blackfury-cutlass=$env:CUTLASS_ROOT" "-Dinkling-blackfury-nvcc=$env:BLACKFURY_NVCC"
```

The build installs `tensorfold-native.exe` and `blackfury-inkling-kernels.dll` together under `zig-out/native/bin`. Both FFN objects and the kernel DLL are built from this tree. Put the matching NVIDIA cuBLAS 13 runtime DLLs on PATH or next to the executable. The reference release pins SHA-256 `1119dbca0a808e0c8850bb4221e330daf0b5ddb348d62d37b6ac533854723df9` for `cublas64_13.dll` and `0f5bc315fef706b5626248ebd74e8a48a9e82fa2f0cad38330f5f70984913107` for `cublasLt64_13.dll`.

For required tool calls or JSON schemas, install the TensorFold grammar module as described in the [Windows build guide](../../docs/WINDOWS.md).

## Run

Download [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/1fb4134b9a74f9681054f4ef82e4bf1f458a2337) and its [DFlash2 drafter](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2). Launch from the checkout root:

```powershell
python tools/blackfury_inkling/serve.py $env:INKLING_MODEL $env:INKLING_DRAFTER --context 131072
```

The configuration in `profile.json` supplies the release settings for one stream, temperature 1, seven trained draft masks, the model template and prefix reuse. The server listens on loopback port 30953 by default. The launcher applies those settings only to the child process.

## Numerical contract

This profile targets the output of [BLACKFURY v1.0.1](https://github.com/Maharajahu/BLACKFURY-Inkling2-Mini). The default TensorFold CUDA route uses a different accumulation order in its QKV projection and a different KV representation. Matching main's generated IDs and logit bits is a separate upstream requirement. [Maintainer's decision](https://github.com/ashhart/TensorFold/issues/5949#issuecomment-7338987861)
