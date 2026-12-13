"""Load Crowd Master for the tools and tests.

By default this is the crowd_master package. With CROWD_MASTER_IMPL=single it is
the single-file copy (crowd_master_v2.py) instead, so the two can be run through
the same measurement. A folder without the package (an older version checked out
for comparison, see CM_ROOT in profile_worker.py) is loaded from its single file.

Either way the result is one namespace with every top-level name of the program,
as the single file's module has, so callers can write cm.Config, cm.Gate, ...
"""
import importlib
import importlib.util
import os
import pkgutil
import sys
import types
from pathlib import Path


def load(root) -> types.ModuleType:
    root = Path(root)
    single = os.getenv("CROWD_MASTER_IMPL", "package") == "single"
    if single or not (root / "crowd_master" / "__init__.py").exists():
        spec = importlib.util.spec_from_file_location("crowd_master_v2", root / "crowd_master_v2.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["crowd_master_v2"] = mod
        spec.loader.exec_module(mod)
        return mod

    sys.path.insert(0, str(root))
    import crowd_master

    ns = types.ModuleType("crowd_master_all")
    for info in pkgutil.walk_packages(crowd_master.__path__, "crowd_master."):
        if info.name.endswith(".__main__"):
            continue                                    # importing it would start the app
        mod = importlib.import_module(info.name)
        ns.__dict__.update({
            name: value for name, value in vars(mod).items()
            if not name.startswith("__")
            and not (isinstance(value, types.ModuleType) and value.__name__.startswith("crowd_master"))
        })
    ns.__file__ = crowd_master.__file__
    return ns
