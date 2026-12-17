# C++ program `gasyolo`

Reads one grey thermal image, finds the gas and saves a picture of it. Runs on an NVIDIA GPU if possible, else on
the CPU. Run all commands from the package folder, in Git Bash (Windows) or bash (Linux).

## Build (Windows)

Install Visual Studio 2022 (C++ desktop), CMake, OpenCV (`vcpkg install opencv4:x64-windows`) and unpack
`onnxruntime-win-x64-gpu_cuda12-1.32.0.zip` from <https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0>.

```bash
cmake -S cpp -B build -G "Visual Studio 17 2022" -A x64 \
  -DONNXRUNTIME_DIR=C:/onnxruntime-win-x64-gpu_cuda12-1.32.0 \
  -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
build/Release/gasyolo.exe model/yolo_gas_1024.onnx data/test100/images/scene_1058.png result.png
```

## Build (Linux, not tested)

```bash
sudo apt install g++ cmake libopencv-dev
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=$HOME/onnxruntime-linux-x64-gpu_cuda12-1.32.0
cmake --build build
./build/gasyolo model/yolo_gas_1024.onnx data/test100/images/scene_1058.png result.png
```

## Run

After building (below), on Windows `build/Release/gasyolo.exe`, on Linux `./build/gasyolo`:

```bash
build/Release/gasyolo.exe model/yolo_gas_1024.onnx data/test100/images/scene_1058.png result.png
```

```
data/test100/images/scene_1058.png: 1 object(s), 55.0 ms on CUDA
  gas 0.98  box (220, 300) - (346, 399)  6961 px
saved result.png
```

Each line is one gas object: confidence, box (x1, y1) - (x2, y2), gas pixels. Use grey (white-hot) images, not
colour palettes.

## Use the GPU

Without this step the program runs on the CPU (about 300 ms per image, same result).

```bash
pip install --target ~/cuda-libs nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-curand-cu12
mkdir -p ~/cuda12 && find ~/cuda-libs/nvidia -name '*.dll' -exec cp {} ~/cuda12/ \;
export PATH="$HOME/cuda12:$PATH"    # in every new terminal, or add it to ~/.bashrc
```

Needs an NVIDIA driver for CUDA 12 (`nvidia-smi` shows `CUDA Version: 12.x` or higher).

## Problems

| Message | Fix |
|---|---|
| `CUDA not available ... running on the CPU` | Do "Use the GPU". |
| `Error 127` | CUDA libraries too old: install them with pip as above. |
| No output at all (Windows) | A DLL is missing next to `gasyolo.exe`: build again, CMake copies them. |
| `Some nodes were not assigned...` | Normal, ignore. |

Tested on Windows 11 with an RTX 4070 (17/12/2026).
