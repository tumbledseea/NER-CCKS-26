"""Check source syntax and the Task1 inference contract without GPU packages."""

import ast
import importlib.util
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def main():
    python_files = sorted((ROOT / "src").rglob("*.py"))
    python_files += sorted((ROOT / "tianchi/travel/src").glob("*.py"))
    python_files += sorted((ROOT / "tianchi/travel/test_b/src").glob("*.py"))
    python_files += [ROOT / "tianchi/travel/vllm_infer.py", ROOT / "scripts/vllm_infer.py"]
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # Check relative imports without installing the GPU training stack.
    for path in (ROOT / "src/llamafactory").rglob("*.py"):
        package = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts[:-1])
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                name = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                base = (ROOT / "src").joinpath(*name.split("."))
                if not base.with_suffix(".py").is_file() and not (base / "__init__.py").is_file():
                    raise ImportError(f"Missing internal module {name} referenced by {path}:{node.lineno}")
    shells = sorted((ROOT / "tianchi/travel/test_b").glob("*.sh"))
    for path in shells:
        subprocess.run(["bash", "-n", str(path)], check=True)
        if "/ai/" in path.read_text():
            raise ValueError(f"Private machine path in {path}")

    tree = ast.parse((ROOT / "tianchi/travel/vllm_infer.py").read_text())
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "vllm_infer")
    supported = {a.arg for a in func.args.args}
    script = (ROOT / "tianchi/travel/test_b/run_task1_mve_beam.sh").read_text()
    args_block = script.split("local args=(", 1)[1].split("python \"${args[@]}\"", 1)[0]
    passed = set(re.findall(r"--([a-z_]+)", args_block))
    if passed - supported:
        raise ValueError(f"Unsupported vLLM arguments: {sorted(passed - supported)}")
    for name in ["README.md", "README_zh.md", "LICENSE", "NOTICE", "CITATION.cff",
                 "paper/main.tex", "paper/acl.sty", "paper/acl_natbib.bst"]:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(name)
    print(f"PASS: {len(python_files)} Python files, {len(shells)} shell scripts, "
          f"{len(passed)} Task1 inference arguments and release entry files")


if __name__ == "__main__":
    main()
