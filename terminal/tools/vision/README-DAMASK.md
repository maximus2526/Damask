# strata-vision in Damask

`strata_vision.cpp`, `own/`, the two `CMakeLists.txt` files, `gpu_arch.h` and the manifest are
copied from [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT), path `terminal/tools/vision`,
commit `f60fcb31` (2026-12-05). Nothing in the tower itself was changed.

Damask had the engine half of pictures already: `--images FILE` / `--image-pad ID` and the
server's `GENI` line take `SVE1` embeddings and place them where `<|image_pad|>` sits. What was
missing was this program, which turns a JPEG/PNG into those embeddings with the model's
`mmproj-BF16.gguf`.

## Build

```cmd
terminal\tools\vision\build.bat
```

MSVC + CUDA 13 + Ninja (the same toolchain `mk12-build.bat` uses), `sm_120`, release. It writes
`bin\strata-vision.exe` (~600 KB). Without CUDA use `-DSTRATA_VISION_CUDA=OFF` in the cmake line
of the script: the CPU tower needs no GPU runtime.

## Run

```cmd
bin\strata-vision.exe --mmproj mmproj-BF16.gguf --gpu
```

It is resident and speaks lines on stdin: `ENC <image> <out.sve>` -> `OK <n_tokens> <nx> <ny> <ms>`,
`QUIT`. The server starts it by itself when the run config has a `"vision"` section
(`mk12-run.bat` writes one when an `mmproj*.gguf` is found and `--vision` is not `off`).

## Measured here

RTX 5070 12 GB, `mmproj-BF16.gguf` (861 MB), 512x512 test image:

| | load | one picture |
|---|---|---|
| GPU | 0.7 s | 35 ms (256 tokens, 16x16, 2048 wide) |
| CPU (12 threads) | 1.6 s | 1.19 s |

Two headers this tree did not have came with the port: `engine/cmake/strata_symbols.cmake` and
`engine/include/strata/core/kpack_path.hpp` (both from the same commit).
