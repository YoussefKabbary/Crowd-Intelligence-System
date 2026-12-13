"""Compare crowd_master_v2.py (the single-file copy) with the crowd_master package.

The single file is where new features are tried; the package is the maintained
version. This lists every class, function and module-level setting that differs
between the two, so a change tried in one can be carried over to the other.
Code is compared as parsed Python (ast), so comments and blank lines are ignored.

    venv\\Scripts\\python.exe tools/compare_single_file.py

Exit code 0 when the only differences are the expected ones listed in EXPECTED
(the lines that locate the project folder, which the single file finds next to
itself and the package finds one level up).
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "crowd_master_v2.py"
PACKAGE = ROOT / "crowd_master"

# Definitions that differ on purpose: they used __file__ to find the project folder.
EXPECTED = {"Config", "AudioPlayerThread", "_LOG_DIR"}


def definitions(tree):
    """name -> ast node for classes, functions and simple assignments at module level."""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node
        elif isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
            out["main"] = node                      # the single file's entry block
    return out


def body_dump(node):
    if isinstance(node, ast.If):                    # __main__ block vs def main()
        return [ast.dump(s) for s in node.body]
    if isinstance(node, ast.FunctionDef) and node.name == "main":
        body = node.body[1:] if isinstance(node.body[0], ast.Expr) else node.body   # skip docstring
        return [ast.dump(s) for s in body]
    return ast.dump(node)


def main() -> int:
    single = definitions(ast.parse(SINGLE.read_text(encoding="utf-8")))
    package = {}
    where = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name in ("__init__.py", "__main__.py"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        for name, node in definitions(ast.parse(path.read_text(encoding="utf-8"))).items():
            if name in package:
                print(f"defined twice in the package: {name} ({where[name]}, {rel})")
            package[name] = node
            where[name] = rel

    only_single = sorted(set(single) - set(package))
    only_package = sorted(set(package) - set(single) - {"PROJECT_DIR"})
    differ = sorted(n for n in set(single) & set(package) if body_dump(single[n]) != body_dump(package[n]))

    for name in only_single:
        print(f"only in crowd_master_v2.py : {name}")
    for name in only_package:
        print(f"only in the package        : {name}  ({where[name]})")
    for name in differ:
        tag = "expected" if name in EXPECTED else "DIFFERS "
        print(f"{tag}                   : {name}  ({where[name]})")
    same = len(set(single) & set(package)) - len(differ)
    print(f"\n{same} identical, {len(differ)} different, "
          f"{len(only_single)} only in the single file, {len(only_package)} only in the package")
    unexpected = only_single or only_package or (set(differ) - EXPECTED)
    return 1 if unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
