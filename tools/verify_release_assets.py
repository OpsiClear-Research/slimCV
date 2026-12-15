"""Verify SlimCV release uploads downloaded into separate artifact directories (Python 3.11+)."""
import argparse
from email.parser import BytesHeaderParser
import json
from pathlib import Path
import tarfile
import tomllib
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def _inventory(version: str) -> dict[str, str]:
    assets = {"wasm-package": f"slimcv-wasm-{version}.tgz"}
    for system, runner, platform in (
        ("linux", "ubuntu-latest", "linux_x86_64"),
        ("windows", "windows-latest", "win_amd64"),
    ):
        assets[f"sdk-{system}-x86_64"] = f"slimcv-sdk-{system}-x86_64.tar.gz"
        for python in ("3.11", "3.12", "3.13"):
            abi = "cp" + python.replace(".", "")
            assets[f"wheel-{runner}-py{python}"] = f"slimcv-{version}-{abi}-{abi}-{platform}.whl"
    return assets


def _check_entries(directory: Path, expected: set[str]) -> None:
    names = set()
    for entry in directory.iterdir():
        if entry.is_symlink():
            raise ValueError(f"Unexpected symlink: {entry}")
        names.add(entry.name)
    if names != expected:
        raise ValueError(f"{directory}: missing {sorted(expected - names)}, extra {sorted(names - expected)}")


def _check_wheel(path: Path, version: str) -> None:
    info = f"slimcv-{version}.dist-info"
    parser = BytesHeaderParser()
    with ZipFile(path) as wheel:
        metadata = parser.parsebytes(wheel.read(f"{info}/METADATA"))
        tags = parser.parsebytes(wheel.read(f"{info}/WHEEL")).get_all("Tag")
    if metadata["Name"] != "slimcv" or metadata["Version"] != version:
        raise ValueError(f"Expected slimcv {version} in METADATA")
    if tags != [path.stem.removeprefix(f"slimcv-{version}-")]:
        raise ValueError(f"WHEEL tags do not match filename: {tags}")


def _check_tarball(path: Path, version: str) -> None:
    with tarfile.open(path, "r:gz") as archive:
        files = {m.name.removeprefix("./"): m for m in archive if m.isfile() and m.size}
        if path.suffix == ".tgz":
            package = json.load(archive.extractfile(files["package/package.json"]))
            if package["name"] != "@slimcv/wasm" or package["version"] != version:
                raise ValueError(f"Expected @slimcv/wasm {version} in package.json")
            required = {"package/dist/index.js", "package/dist/slimcv.wasm"}
        else:
            config = files["lib/cmake/slimcv/slimcvConfigVersion.cmake"]
            lines = archive.extractfile(config).read().decode().splitlines()
            if f'set(PACKAGE_VERSION "{version}")' not in lines:
                raise ValueError(f"Expected CMake package version {version}")
            library = "slimcv.lib" if "-windows-" in path.name else "libslimcv.a"
            required = {f"lib/{library}", "include/slimcv/slimcv_c.h"}
        if missing := required - files.keys():
            raise ValueError(f"Missing or empty files: {sorted(missing)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ref", required=True, help="Full GitHub branch or release tag ref")
    args = parser.parse_args()
    with (ROOT / "pyproject.toml").open("rb") as project:
        version = tomllib.load(project)["project"]["version"]
    if not args.ref.startswith("refs/heads/") and args.ref != f"refs/tags/v{version}":
        parser.error(f"Expected a branch or refs/tags/v{version}, got {args.ref!r}")

    assets = _inventory(version)
    try:
        _check_entries(args.directory, set(assets))
        for artifact, filename in assets.items():
            folder = args.directory / artifact
            _check_entries(folder, {filename})
            path = folder / filename
            if not path.is_file():
                raise ValueError(f"Not a regular file: {path}")
            try:
                if path.suffix == ".whl":
                    _check_wheel(path, version)
                else:
                    _check_tarball(path, version)
            except (BadZipFile, EOFError, KeyError, tarfile.TarError, ValueError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            print(f"Verified {path}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
