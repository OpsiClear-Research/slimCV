# Optimization gaps

**Performance is not release-verified.** One of 15 CPU workloads exceeded its timing limit on an unstable host. WSL rejected both Gaussian baselines. Windows accepted a CPU freeze but rejected the replay and CUDA freeze. Repeat on an idle host without changing thresholds.

AVX-512 and ARM NEON passed under emulation only. Native checks and a two-GPU run are still required; only one RTX 4090 was available.

- Precise Gaussian trailed OpenCV. Opt-in `float32` accumulation beat OpenCV in three of four comparisons but can change threshold masks.
- Keeping images on the GPU helped repeated chains. Host CUDA calls still paid for transfers.
- All 406 Python catalog fixtures passed output checks. These checks were separate from the full timing run.
- WebAssembly improved in Node and Chromium, but the default Gaussian remained slower than native C++ on this host.

See the [full benchmark report](../README.md#optimization-gaps).
