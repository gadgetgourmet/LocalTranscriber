# Third-Party Notices

LocalTranscriber relies on the following open-source libraries, pre-trained models, and runtime components. When distributed as a binary release, these components remain subject to their respective licenses.

| Component | License | Notes |
| --- | --- | --- |
| [PySide6 (Qt for Python)](https://doc.qt.io/qtforpython-6/) | LGPLv3 / GPLv2 | Dynamically linked GUI framework in `--onedir` binary distributions |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | MIT | Fast Whisper inference engine + Silero VAD ONNX asset |
| [CTranslate2](https://github.com/OpenNMT/CTranslate2) | MIT | Optimized CPU/CUDA Transformer inference backend |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 | Local speaker embedding extraction (`wespeaker_en_voxceleb_resnet34_LM.onnx`) |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT | ONNX model inference runtime |
| [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) / PortAudio | MIT | Windows WASAPI loopback and microphone capture |
| [sounddevice](https://python-sounddevice.readthedocs.io/) / PortAudio | MIT | macOS CoreAudio microphone capture |
| [MLX](https://github.com/ml-explore/mlx) & [mlx-whisper](https://github.com/ml-explore/mlx-examples) | MIT | Apple Silicon Metal GPU Whisper inference (`macOS-arm64`) |
| [NumPy](https://numpy.org/) & [SciPy](https://scipy.org/) | BSD-3-Clause | Audio resampling, RMS metering, and hierarchical clustering |
| NVIDIA CUDA / cuBLAS / cuDNN (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) | NVIDIA Software License Agreement | Bundled only in Windows `-CUDA` release installers for NVIDIA GPU acceleration |

## Pre-trained Models Downloaded on First Use
- **Whisper models** (`large-v3-turbo`, `large-v3`, `distil-large-v3`, `medium`, `small`, `base`, `tiny`) are downloaded on demand from Hugging Face (`Systran/faster-whisper-*` / `mobiuslabsgatti/faster-whisper-large-v3-turbo` on Windows, `mlx-community/whisper-*` on Apple Silicon; MIT/Apache-2.0 depending on model).
- **WeSpeaker speaker embedding model** (`wespeaker_en_voxceleb_resnet34_LM.onnx`) is downloaded on demand from `k2-fsa/sherpa-onnx` releases (Apache-2.0).
