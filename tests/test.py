import importlib
from pathlib import Path
import pytest

SRC_MODULES = [
    f"src.{p.stem}"
    for p in Path("src").glob("*.py")
    if p.name != "__init__.py"
]


@pytest.mark.parametrize("module_name", SRC_MODULES)
def test_module_imports_and_no_name_errors(module_name):
  mod = importlib.import_module(module_name)
  assert mod is not None
