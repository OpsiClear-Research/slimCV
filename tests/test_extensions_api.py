"""Contract and presence tests for SlimCV native extension APIs in spec/extensions.json."""
import importlib
import inspect
import json
from pathlib import Path
import slimcv

ROOT = Path(__file__).resolve().parents[1]


def test_extensions_spec_exports_and_types():
    spec = json.loads((ROOT / "spec" / "extensions.json").read_text(encoding="utf-8"))
    for mod_name in spec.get("modules", ()):
        mod = importlib.import_module(f"slimcv.{mod_name}")
        assert hasattr(slimcv, mod_name.split(".", 1)[0])
        assert len(getattr(mod, "__all__", ())) > 0, mod_name

    for entry in spec["entries"]:
        dotted = entry["api"]
        mod_path, attr = dotted.rsplit(".", 1)
        mod = importlib.import_module(f"slimcv.{mod_path}")
        assert attr in getattr(mod, "__all__", ()), f"{dotted} missing from __all__"
        obj = getattr(mod, attr)
        if entry["kind"] == "class":
            assert inspect.isclass(obj), f"{dotted} expected class"
        else:
            assert callable(obj), f"{dotted} expected callable"
