"""Executable repository, documentation, dispatch, and provenance contracts (W03/W06/W07/W09/W10)."""
import ast
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]

GENERATED_DIRS = {"build", "dist", "__pycache__", ".pytest_cache", "node_modules"}
GENERATED_SUFFIXES = (".whl", ".tgz", ".tar.gz", ".zip", ".pyd", ".so", ".dll", ".lib", ".a", ".wasm")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)")


def test_no_tracked_generated_files_and_gitignore_rules():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("build/", "*.whl", "*.tgz"):
        assert pattern in gitignore

    if not (ROOT / ".git").exists():
        return
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    for rel in out.splitlines():
        parts = Path(rel).parts
        assert not any(p in GENERATED_DIRS for p in parts), f"Tracked generated dir: {rel}"
        assert not rel.startswith("wasm/dist/"), f"Tracked wasm dist output: {rel}"
        lower = rel.lower()
        assert not any(lower.endswith(suf) for suf in GENERATED_SUFFIXES), f"Tracked binary/archive: {rel}"


def test_no_retired_tree_attributes():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for line in attributes.splitlines():
        pattern = line.lstrip().lstrip("/")
        assert not pattern.startswith(("coverage/", "tools/")), line


def test_no_retired_fixture_headers():
    paths = (
        "tests/fixtures/draw_multiblock_lbp_sdk_minimum_v1.hpp",
        "tests/fixtures/draw_multiblock_lbp_sdk_modern_v1.hpp",
        "tests/fixtures/find_boundaries_originals_v1.hpp",
        "tests/fixtures/finite_radon_exceptional_saved_v1.hpp",
        "tests/fixtures/finite_radon_saved_v2.hpp",
        "tests/fixtures/join_segmentations_originals_v1.hpp",
        "tests/fixtures/mark_boundaries_native_saved_v1.hpp",
        "tests/fixtures/mark_wide_outer_sdk_v1.hpp",
        "tests/fixtures/regular_grid_originals_v1.hpp",
        "tests/fixtures/variation_of_information_saved_v1.hpp",
        "tests/profile_coordinates_golden.hpp",
    )
    for rel in paths:
        assert not (ROOT / rel).exists(), rel


def test_wasm_pthread_build_and_browser_guard():
    wasm_cmake = (ROOT / "wasm" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "-pthread" in wasm_cmake
    assert "-sPTHREAD_POOL_SIZE=" in wasm_cmake

    wasm_ts = (ROOT / "wasm" / "ts" / "index.ts").read_text(encoding="utf-8")
    assert "export function assertBrowserPthreadSupport(" in wasm_ts
    assert "crossOriginIsolated" in wasm_ts
    assert "SharedArrayBuffer" in wasm_ts
    assert (ROOT / "wasm" / "test" / "test_pthread_guard.mjs").is_file()


def test_markdown_links():
    assert not (ROOT / "docs" / "OPENCV_MATLAB_CANDIDATES.md").exists()
    if (ROOT / ".git").exists():
        rels = subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT, text=True).splitlines()
        md_files = [ROOT / rel for rel in rels]
    else:
        md_files = [
            p for p in ROOT.rglob("*.md")
            if not any(part in GENERATED_DIRS for part in p.relative_to(ROOT).parts)
        ]
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for target in MARKDOWN_LINK_RE.findall(text):
            if "://" in target or target.startswith("mailto:"):
                continue
            resolved = (md_path.parent / target).resolve()
            assert resolved.exists(), f"Broken Markdown link in {md_path.relative_to(ROOT)}: {target}"


def test_api_spec_callable_schema_and_provider_consistency():
    spec = json.loads((ROOT / "spec" / "api.json").read_text(encoding="utf-8"))
    required_keys = {
        "api", "kind", "signature", "implementation",
        "native_default_case_dtypes", "execution_kind", "parity_test", "benchmark",
    }
    for entry in spec["entries"]:
        if entry["kind"] != "callable":
            continue
        assert required_keys <= set(entry), entry["api"]
        assert isinstance(entry["native_default_case_dtypes"], list), entry["api"]
        if entry["execution_kind"] == "primitive-provider":
            assert entry["native_default_case_dtypes"] == [], entry["api"]
            assert entry["implementation"] != "native-partial", entry["api"]


def test_numerical_and_dispatch_source_contracts():
    cmake_files = [ROOT / "CMakeLists.txt", *sorted((ROOT / "cmake").glob("*.cmake"))]
    for cmake_path in cmake_files:
        cmake_text = cmake_path.read_text(encoding="utf-8")
        rel = cmake_path.relative_to(ROOT).as_posix()
        for line in cmake_text.splitlines():
            if "-mfma" in line:
                assert "set_source_files_properties(" in line, f"Unexpected global -mfma line in {rel}: {line}"
        for part in cmake_text.split("add_compile_options")[1:]:
            assert "-mfma" not in part.splitlines()[0], f"Forbidden -mfma in add_compile_options in {rel}"

    fft_impl = (ROOT / "src" / "fft_impl.hpp").read_text(encoding="utf-8")
    pocketfft_omp = (ROOT / "third_party" / "pocketfft" / "pocketfft_openmp.h").read_text(encoding="utf-8")
    assert "SLIMCV_POCKETFFT_OPENMP" in fft_impl
    assert "SLIMCV_POCKETFFT_OPENMP" in pocketfft_omp
    assert "SKIMAGEXX_POCKETFFT_OPENMP" not in fft_impl
    assert "SKIMAGEXX_POCKETFFT_OPENMP" not in pocketfft_omp

    assert "#define POCKETFFT_CACHE_SIZE 16" in fft_impl
    assert "std::array<std::shared_ptr<T>, 4> recent;" in pocketfft_omp

    readme = (ROOT / "third_party" / "README.md").read_text(encoding="utf-8")
    assert "does not yet register native resize/rescale coverage" not in readme
    assert "still do not register public resize/rescale coverage" not in readme


def test_vendor_provenance_and_license_packaging():
    prov = json.loads((ROOT / "third_party" / "vendor-provenance.json").read_text(encoding="utf-8"))
    for rel, meta in prov["artifacts"].items():
        path = ROOT / rel
        assert path.is_file(), rel
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == meta["sha256"], rel
        if "nonblank_lines" in meta:
            nonblank = sum(1 for ln in data.decode("utf-8").splitlines() if ln.strip())
            assert nonblank == meta["nonblank_lines"], rel

    substrings = prov["pocketfft_required_notice_substrings"]
    for rel in (
        "third_party/pocketfft/pocketfft_hdronly.h",
        "third_party/pocketfft/pocketfft_openmp.h",
        "third_party/pocketfft/LICENSE.md",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        for s in substrings:
            assert s in text, f"Missing notice substring {s!r} in {rel}"

    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["license"] == "Apache-2.0"
    lic_files = set(pyproj["project"]["license-files"])
    assert {"LICENSE", "NOTICE", "third_party/pocketfft/LICENSE.md", "third_party/scikit-image-LICENSE.txt",
            "third_party/numpy-LICENSE.txt", "third_party/scipy-ndimage-LICENSE.txt"} <= lic_files

    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "NOTICE" in cmake_text
    assert "third_party/pocketfft/LICENSE.md" in cmake_text
    assert "third_party/scikit-image-LICENSE.txt" in cmake_text

    wasm_build = (ROOT / "wasm" / "scripts" / "build.sh").read_text(encoding="utf-8")
    assert "NOTICE" in wasm_build
    assert "pocketfft/LICENSE.md" in wasm_build
    assert "-LICENSE.txt" in wasm_build


def test_zero_python_logic_thin_nanobind_surface():
    pkg_dir = ROOT / "python" / "slimcv"
    py_files = sorted(p.relative_to(pkg_dir).as_posix() for p in pkg_dir.rglob("*.py"))
    assert py_files == ["__init__.py"], py_files

    init_src = (pkg_dir / "__init__.py").read_text(encoding="utf-8")
    assert len(init_src.splitlines()) <= 55
    tree = ast.parse(init_src)
    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert defs == [], f"Unexpected defs/classes in __init__.py: {defs}"
    for forbidden in ("skimage", "scipy", "matplotlib", "dask", "networkx", "sklearn", "PIL", "imageio"):
        assert forbidden not in init_src, forbidden

    assert (pkg_dir / "py.typed").is_file()
    assert list(pkg_dir.rglob("*.pyi")), "Expected generated nanobind .pyi stubs under python/slimcv"

    if importlib.util.find_spec("slimcv") is None:
        return

    import slimcv
    assert not hasattr(slimcv, "set_fallback_enabled")
    assert not hasattr(slimcv, "FallbackWarning")
    ext_spec = json.loads((ROOT / "spec" / "extensions.json").read_text(encoding="utf-8"))
    submodules = (
        "color", "data", "draw", "exposure", "feature", "filters", "future", "graph",
        "io", "measure", "metrics", "morphology", "registration", "restoration",
        "segmentation", "transform", "util",
        "filters.rank", "filters.rank.generic", "filters.rank.bilateral",
        *ext_spec.get("modules", ()),
    )
    for sub in submodules:
        mod = importlib.import_module(f"slimcv.{sub}")
        assert getattr(mod, "__file__", None) is None, sub
        assert len(getattr(mod, "__all__", ())) > 0, sub


BACKTICK_REPO_PATH_RE = re.compile(
    r"`((?:src|include|formal|tools|tests|spec|third_party|python|benchmarks|wasm|docs)/[A-Za-z0-9_./-]+)`"
)


def test_docs_have_no_stale_wave4_references_or_missing_paths():
    if (ROOT / ".git").exists():
        rels = subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT, text=True).splitlines()
    else:
        rels = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.md")]
    forbidden = (
        "set_fallback_enabled",
        "FallbackWarning",
        "python/slimcv/_registry.py",
        "python/slimcv/_compat.py",
        "python/slimcv/_namespace.py",
        ".[compat]",
        "OPENCV_MATLAB_CANDIDATES.md",
    )
    for rel in rels:
        if rel == "third_party/pocketfft/LICENSE.md":
            continue
        text = (ROOT / rel).read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Stale Wave-4 token {token!r} in {rel}"
        for match in BACKTICK_REPO_PATH_RE.findall(text):
            if any(ch in match for ch in ("*", "<", ">", "{", "}")):
                continue
            assert (ROOT / match).exists(), f"Missing backticked repo path {match!r} in {rel}"


def test_pyproject_lean_runtime_dependencies():
    pyproj = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproj["project"]
    assert "compat" not in project.get("optional-dependencies", {})
    for dep in project.get("dependencies", ()):
        low = dep.lower()
        for heavy in ("scikit-image", "scipy", "matplotlib", "networkx", "dask", "scikit-learn"):
            assert heavy not in low, f"Unexpected heavy runtime dependency: {dep}"


def test_pruned_agent_docs_stay_pruned():
    for rel in (
        "AGENTS.md",
        "docs/RELEASE_NOTES_v0.1.0.md",
        "formal/README.md",
        "docs/OPENCV_MATLAB_CANDIDATES.md",
    ):
        assert not (ROOT / rel).exists(), f"Pruned doc must not return: {rel}"

    if (ROOT / ".git").exists():
        tracked_md = [
            line.strip()
            for line in subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT, text=True).splitlines()
            if line.strip()
        ]
    else:
        tracked_md = [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*.md")
            if "build" not in p.relative_to(ROOT).parts
        ]
    assert tracked_md, "Expected tracked markdown files"
    for rel in tracked_md:
        if rel.endswith("LICENSE.md") or rel == "README.md":
            continue
        size = (ROOT / rel).stat().st_size
        assert size <= 1024, f"Active tracked markdown {rel} exceeds 1024 B limit ({size} B)"


def test_no_shadowed_top_level_definitions_in_python_scripts():
    for folder in ("tools", "formal", "tests", "benchmarks"):
        base = ROOT / folder
        if not base.exists():
            continue
        for py_path in sorted(base.rglob("*.py")):
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            seen: dict[str, int] = {}
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    assert node.name not in seen, (
                        f"Duplicate top-level definition {node.name!r} in {py_path.relative_to(ROOT)} "
                        f"(lines {seen[node.name]} and {node.lineno})"
                    )
                    seen[node.name] = node.lineno


def test_api_spec_minimal_tree_and_locators():
    spec = json.loads((ROOT / "spec" / "api.json").read_text(encoding="utf-8"))
    entries = spec["entries"]
    assert len(entries) == 434
    assert not (ROOT / "python" / "slimcv" / "_data_assets").exists()

    for e in entries:
        assert "surfaces" not in e and "python_omission_reason" not in e, e["api"]
        for key in ("parity_test", "benchmark"):
            loc = e.get(key)
            if loc is None:
                continue
            rel = loc.split("::", 1)[0]
            assert (ROOT / rel).is_file(), f"Missing {key} locator {loc!r} for {e['api']}"

    core_dir = ROOT / "python" / "slimcv" / "_core"
    stub_apis: set[str] = set()
    for pyi in sorted(core_dir.rglob("*.pyi")):
        rel = pyi.relative_to(core_dir).with_suffix("")
        mod_name = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
        if not mod_name or mod_name == "color.rgb_colors":
            continue
        text = pyi.read_text(encoding="utf-8")
        m_all = re.search(r"^__all__\s*(?::\s*\w+\s*)?=\s*(\[[^\]]*\]|\([^)]*\))", text, re.MULTILINE | re.DOTALL)
        if m_all:
            for item in ast.literal_eval(m_all.group(1)):
                if isinstance(item, str):
                    stub_apis.add(f"{mod_name}.{item}")
        for line in text.splitlines():
            m_cls = re.match(r"^class\s+(FailedEstimationAccessError)\b", line)
            if m_cls:
                stub_apis.add(f"{mod_name}.{m_cls.group(1)}")

    ext_spec_path = ROOT / "spec" / "extensions.json"
    assert ext_spec_path.is_file(), "Missing spec/extensions.json"
    ext_spec = json.loads(ext_spec_path.read_text(encoding="utf-8"))
    ext_entries = ext_spec["entries"]
    ext_required = {"api", "kind", "signature", "cpp_header", "wasm_supported", "test"}
    for e in ext_entries:
        assert ext_required <= set(e), e.get("api")
        assert (ROOT / e["cpp_header"]).is_file(), f"Missing cpp_header {e['cpp_header']!r} for {e['api']}"
        test_rel = e["test"].split("::", 1)[0]
        assert (ROOT / test_rel).is_file(), f"Missing extension test locator {e['test']!r} for {e['api']}"

    expected_apis = {e["api"] for e in entries}
    ext_apis = {e["api"] for e in ext_entries}
    assert expected_apis.isdisjoint(ext_apis), f"Overlap between api.json and extensions.json: {expected_apis & ext_apis}"
    assert stub_apis == expected_apis | ext_apis

    heavy_re = re.compile(
        r'module_::import_\(\s*"(skimage|scipy|matplotlib|dask|networkx|sklearn|PIL|imageio)\b'
    )
    for src_path in sorted((ROOT / "src").glob("*.[ch]pp")):
        text = src_path.read_text(encoding="utf-8", errors="replace")
        m = heavy_re.search(text)
        assert m is None, f"Forbidden heavy Python import {m.group(0)!r} in {src_path.name}"


def test_project_version_synchronized():
    cmake_text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m_cmake = re.search(r"\bproject\(\s*slimcv\s+VERSION\s+([^\s)]+)", cmake_text)
    assert m_cmake is not None, "Missing project(slimcv VERSION ...) in CMakeLists.txt"
    cmake_ver = m_cmake.group(1)

    pyproject_ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

    init_text = (ROOT / "python" / "slimcv" / "__init__.py").read_text(encoding="utf-8")
    m_init = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init_text, re.MULTILINE)
    assert m_init is not None, "Missing __version__ in python/slimcv/__init__.py"
    init_ver = m_init.group(1)

    wasm_ver = json.loads((ROOT / "wasm" / "package.json").read_text(encoding="utf-8"))["version"]

    assert cmake_ver == pyproject_ver == init_ver == wasm_ver, (
        f"Version mismatch: CMakeLists.txt={cmake_ver!r}, pyproject.toml={pyproject_ver!r}, "
        f"__init__.py={init_ver!r}, wasm/package.json={wasm_ver!r}"
    )


def test_gitattributes_has_no_dead_exact_rules():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    for raw_line in attributes.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pattern = line.split()[0].lstrip("/")
        if any(ch in pattern for ch in "*?["):
            continue
        assert (ROOT / pattern).exists(), f"Dead exact .gitattributes rule: {pattern}"


def test_cmake_source_lists_match_src_tree():
    sources_cmake = ROOT / "cmake" / "SlimCVSources.cmake"
    assert sources_cmake.is_file(), "Missing cmake/SlimCVSources.cmake"
    stripped = "\n".join(line.split("#", 1)[0] for line in sources_cmake.read_text(encoding="utf-8").splitlines())
    lists: dict[str, list[str]] = {}
    for match in re.finditer(r"\bset\s*\(\s*(SLIMCV_[A-Z0-9_]+)\b([^)]*)\)", stripped):
        var = match.group(1)
        tokens = [tok.strip('"') for tok in match.group(2).split() if tok.strip('"')]
        lists[var] = tokens

    leaf_vars = [
        "SLIMCV_SHARED_CORE_SOURCES",
        "SLIMCV_NATIVE_ONLY_CORE_SOURCES",
        *sorted(v for v in lists if v.startswith("SLIMCV_AVX2_") and v != "SLIMCV_AVX2_SOURCES"),
        "SLIMCV_AVX512_SOURCES",
        "SLIMCV_NEON_SOURCES",
        "SLIMCV_PYTHON_SOURCES",
    ]
    assert "SLIMCV_AVX2_BASE_SOURCES" in leaf_vars
    all_entries: list[str] = []
    for var in leaf_vars:
        assert var in lists and lists[var], f"Missing or empty source list {var}"
        entries = [tok for tok in lists[var] if not tok.startswith("${")]
        assert len(entries) == len(lists[var]), f"Unexpected variable reference in leaf list {var}"
        assert len(entries) == len(set(entries)), f"Duplicate entries in {var}"
        all_entries.extend(entries)

    assert len(all_entries) == len(set(all_entries)), "Duplicate source across SlimCVSources.cmake lists"

    if (ROOT / ".git").exists():
        # Include new translation units before staging, just as in a source archive.
        expected = set(subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "src/*.cpp"],
            cwd=ROOT, text=True,
        ).splitlines())
    else:
        expected = {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").glob("*.cpp")}

    assert set(all_entries) == expected
