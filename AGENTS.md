# SlimCV Development

Run commands from the repository root unless the command changes directories. Use separate build directories for each toolchain.

## Windows MSVC and Ninja

Run in Developer PowerShell for Visual Studio with Ninja available.

```powershell
cmake -S . -B build/msvc -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/msvc --parallel
Remove-Item Env:SLIMCV_DISABLE_SIMD -ErrorAction SilentlyContinue
ctest --test-dir build/msvc --output-on-failure
$env:SLIMCV_DISABLE_SIMD = '1'
ctest --test-dir build/msvc --output-on-failure
Remove-Item Env:SLIMCV_DISABLE_SIMD
```

## WSL GCC 13 and Ninja

```bash
cmake -S . -B build/gcc13 -G Ninja -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/gcc13 --parallel
env -u SLIMCV_DISABLE_SIMD ctest --test-dir build/gcc13 --output-on-failure
SLIMCV_DISABLE_SIMD=1 ctest --test-dir build/gcc13 --output-on-failure
```

## Python 3.11 and 3.13

Run both versions with the platform toolchain available. Test normal dispatch and forced scalar execution in separate processes.

```powershell
foreach ($version in '3.11', '3.13') {
    py "-$version" -m venv "build/venv-msvc-$version"
    $python = "build/venv-msvc-$version/Scripts/python.exe"
    & $python -m pip install ".[test]"
    Remove-Item Env:SLIMCV_DISABLE_SIMD -ErrorAction SilentlyContinue
    & $python -m pytest
    $env:SLIMCV_DISABLE_SIMD = '1'
    & $python -m pytest
    Remove-Item Env:SLIMCV_DISABLE_SIMD
}
```

```bash
for version in 3.11 3.13; do
    "python$version" -m venv "build/venv-gcc13-$version"
    python_exe="build/venv-gcc13-$version/bin/python"
    CXX=g++-13 "$python_exe" -m pip install --config-settings "build-dir=build/gcc13-wheel/{wheel_tag}" '.[test]'
    env -u SLIMCV_DISABLE_SIMD "$python_exe" -m pytest
    SLIMCV_DISABLE_SIMD=1 "$python_exe" -m pytest
done
```

## WSL Emscripten

With the Emscripten SDK installed, activate its environment before building.

```bash
source "$HOME/emsdk/emsdk_env.sh"
cd wasm
npm ci
SLIMCV_WASM_BUILD_DIR="$PWD/../build/wasm" bash scripts/build.sh
npm test
```

## Engineering Discipline

- Keep changes scoped and verify the entry points and input cases they affect. Record compiler and interpreter versions, commands, and results when reporting parity.
- Keep the Python wheel lean with `SLIMCV_INSTALL_SDK=OFF`. Enable it explicitly when validating the installed C++ SDK.
- Keep generated files out of commits. Remove any `.whl` and `.tgz` build archives after verification.
