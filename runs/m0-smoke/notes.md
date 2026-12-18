# m0-smoke: Kaggle 2x T4 smoke test (2026-12-18)
Kernel: private `mdadnankhalid/m0-smoke-t4x2`, script, `machine_shape: NvidiaTeslaT4` (= GPU T4 x2), internet off.
Pushed 04:56:06Z, COMPLETE by 04:56:56Z (under 1 min wall time).
- torch 2.11.0+cu130, CUDA 13.0, cuDNN 9.27; `device_count` 2
- cuda:0 Tesla T4 15.6 GB: fp16 4096x4096 matmul 23.68 TFLOPS
- cuda:1 Tesla T4 15.6 GB: fp16 4096x4096 matmul 22.63 TFLOPS
(T4 peak fp16 tensor-core throughput is about 65 TFLOPS, so these are realistic dense-matmul numbers.)
Raw output: output/ (git-ignored). Kernel source: kernel/ (git-ignored).
