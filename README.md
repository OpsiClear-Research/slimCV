# SlimCV

## Quick Start

- Python: `pip install .`
- C++20 CMake/CTest: `cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON && cmake --build build/native --parallel && ctest --test-dir build/native --output-on-failure`
- WebAssembly: `cd wasm && npm ci && bash scripts/build.sh && npm test`
