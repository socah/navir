"""Helpers for loading same-named modules from both repository trees."""

import ast
import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path


REPRO_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_ROOT = REPRO_ROOT.parent / "akida-speech-recognition"
ORIGINAL_AVAILABLE = ORIGINAL_ROOT.is_dir()


@contextmanager
def temporary_modules(replacements):
    previous = {name: sys.modules.get(name) for name in replacements}
    sys.modules.update(replacements)
    try:
        yield
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_module(root, relative_path, name, replacements=None):
    """Load a module by path under a unique name, restoring import stubs."""
    path = root / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with temporary_modules(replacements or {}):
        spec.loader.exec_module(module)
    return module


def optional_import_stub(name):
    """Return a harmless module used for an import not exercised by a test."""
    return types.ModuleType(name)


def load_functions_from_source(path, function_names):
    """Compile selected pure functions without importing their heavy script."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    selected = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in function_names
    ]
    missing = set(function_names) - {node.name for node in selected}
    if missing:
        raise AssertionError(f"Missing functions in {path}: {sorted(missing)}")
    namespace = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in function_names}
