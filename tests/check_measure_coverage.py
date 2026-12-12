"""Run pytest and list public Python functions without a successful return.

This includes helpers. The check measures function coverage. Numerical accuracy
depends on the assertions within the tests.
"""

import importlib
import inspect
import pkgutil
import sys
from collections import Counter
from pathlib import Path

import nthwise
import pytest


def public_functions():
    """Count definitions once at their defining module, ignoring re-exports."""
    for module in pkgutil.walk_packages(nthwise.__path__, "nthwise."):
        if any(part.startswith("_") for part in module.name.split(".")):
            continue
        loaded = importlib.import_module(module.name)
        for name, fn in inspect.getmembers(loaded, inspect.isfunction):
            if fn.__module__ == module.name and not name.startswith("_"):
                yield fn.__code__, f"{module.name}.{name}"


def main():
    functions = dict(public_functions())
    missing = functions.copy()

    def record(frame, event, arg):
        # All public functions here return a result. An exception also
        # triggers a return event, but with None as its argument.
        if event == "return" and arg is not None:
            missing.pop(frame.f_code, None)

    print(f"Testing {nthwise.__file__}")
    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        result = pytest.main([str(Path(__file__).parent), *sys.argv[1:]])
    finally:
        sys.setprofile(previous)
    groups = Counter(name.split(".")[1] for name in functions.values())
    called = Counter(
        name.split(".")[1] for code, name in functions.items() if code not in missing
    )
    for group in sorted(groups):
        print(f"{group}  {called[group]}/{groups[group]}")
    print(
        f"Public Python functions returning a result  {len(functions) - len(missing)}/{len(functions)}"
    )
    for name in sorted(missing.values()):
        print(f"No successful result  {name}")
    return int(result) or int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
