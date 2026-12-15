"""The package stays standard library only at run time.

Only the lab scripts, which a lab's Python runs by path or from its source, reach transformers,
vllm or torch, and only through importlib inside functions; the launcher reaches nothing beyond
the standard library. No module imports them, not even each other.
"""

import ast
import sys

from test_results import ROOT

PACKAGE = ROOT / "src" / "seamcheck"
LAB_SCRIPTS = frozenset({"_hf_helper.py", "_hf_serve.py", "_vllm_render.py", "_vllm_facts.py"})
STDLIB = frozenset(sys.stdlib_module_names)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _modules():
    return sorted(PACKAGE.glob("*.py"))


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=path.name)


def _imports(tree):
    """Every module an import statement can load, dotted; a relative import is from seamcheck."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = "seamcheck" + (f".{base}" if base else "")
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names)


def _is_import_call(func):
    if isinstance(func, ast.Attribute):
        return func.attr == "import_module"
    return isinstance(func, ast.Name) and func.id in {"import_module", "__import__"}


def _dynamic_imports(tree):
    """(name, inside a function) for each import_module or __import__ call; name None if not a
    string literal."""
    found = []

    def visit(node, inside):
        if isinstance(node, ast.Call) and _is_import_call(node.func):
            first = node.args[0] if node.args else None
            literal = isinstance(first, ast.Constant) and isinstance(first.value, str)
            found.append((first.value if literal else None, inside))
        for child in ast.iter_child_nodes(node):
            visit(child, inside or isinstance(node, FUNCTIONS))

    visit(tree, False)
    return found


def _outside(name, allowed):
    return name.split(".")[0] not in allowed


def test_the_lab_scripts_are_in_the_package():
    assert LAB_SCRIPTS <= {path.name for path in _modules()}


def test_the_package_imports_only_the_standard_library_and_itself():
    allowed = STDLIB | {"seamcheck"}
    hits = []
    for path in _modules():
        if path.name in LAB_SCRIPTS:
            continue
        tree = _tree(path)
        hits += [f"{path.name}: {name}" for name in _imports(tree) if _outside(name, allowed)]
        hits += [
            f"{path.name}: import_module({name!r})"
            for name, _ in _dynamic_imports(tree)
            if name is None or _outside(name, allowed)
        ]
    assert hits == []


def test_the_lab_scripts_import_the_standard_library_and_load_the_rest_inside_functions():
    hits = []
    for name in sorted(LAB_SCRIPTS):
        tree = _tree(PACKAGE / name)
        # Not even seamcheck: the lab venv runs them under -I, without the package.
        hits += [f"{name}: {module}" for module in _imports(tree) if _outside(module, STDLIB)]
        hits += [
            f"{name}: import_module({module!r}) outside a function"
            for module, inside in _dynamic_imports(tree)
            if not inside
        ]
    assert hits == []
    loaded = {module for module, _ in _dynamic_imports(_tree(PACKAGE / "_hf_helper.py"))}
    assert {"transformers", "torch"} <= loaded
    loaded = {module for module, _ in _dynamic_imports(_tree(PACKAGE / "_vllm_facts.py"))}
    assert {"vllm.platforms", "torch"} <= loaded


def test_the_launcher_loads_nothing_but_the_standard_library():
    # The distro's /usr/bin/python3 runs it under -I -S, beside no package at all.
    tree = _tree(PACKAGE / "_vllm_render.py")
    assert [module for module in _imports(tree) if _outside(module, STDLIB)] == []
    assert _dynamic_imports(tree) == []


def test_no_module_imports_the_lab_scripts():
    stems = {name.removesuffix(".py") for name in LAB_SCRIPTS}
    hits = []
    for path in _modules():
        tree = _tree(path)
        names = [*_imports(tree), *(name for name, _ in _dynamic_imports(tree) if name)]
        hits += [f"{path.name}: {name}" for name in names if stems & set(name.split("."))]
    assert hits == []
