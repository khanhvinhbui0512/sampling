"""Evaluate function calls through a JSON bridge between separate Linux sandboxes."""

import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time


# Public examples from the four task statements. Only these checks guide search.
PUBLIC = {
    "HumanEval/0": ("has_close_elements", [
        "assert not candidate([1.0, 2.0, 3.0], 0.5)",
        "assert candidate([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)"]),
    "HumanEval/1": ("separate_paren_groups", [
        'assert candidate("( ) (( )) (( )( ))") == ["()", "(())", "(()())"]']),
    "HumanEval/2": ("truncate_number", ["assert abs(candidate(3.5) - 0.5) < 1e-8"]),
    "HumanEval/3": ("below_zero", [
        "assert not candidate([1, 2, 3])", "assert candidate([1, 2, -4, 5])"]),
}


def public_inputs(case):
    return {key: case[key] for key in ("entry_point", "imports", "public_test")}


def load_cases(path):
    opener = gzip.open if path.suffix == ".gz" else open
    cases = {}
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            case = json.loads(line)
            task_id = case["task_id"]
            if task_id in PUBLIC:
                if task_id in cases:
                    raise ValueError(f"Duplicate task: {task_id}")
                cases[task_id] = case
    if set(cases) != set(PUBLIC):
        raise ValueError("Expected the official HumanEval tasks 0 through 3.")
    for task_id, (entry, assertions) in PUBLIC.items():
        case = cases[task_id]
        if case["entry_point"] != entry:
            raise ValueError(f"Unexpected function signature for {task_id}")
        case["public_test"] = "def check(candidate):\n    " + "\n    ".join(assertions)
        imports = [ast.unparse(node) for node in ast.parse(case["prompt"]).body
                   if isinstance(node, (ast.Import, ast.ImportFrom))]
        case["imports"] = "\n".join(imports)
    return [cases[key] for key in PUBLIC]


def extract(text):
    match = re.search(r"^`{3}(?:python|py)?[ \t]*\n(.*?)^`{3}[ \t]*$", text,
                      flags=re.MULTILINE | re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip("\n")


def structure(code, entry):
    """Hash the executable AST, excluding formatting, comments and docstrings."""
    try:
        tree = ast.parse(code)
        if not any(isinstance(n, ast.FunctionDef) and n.name == entry for n in tree.body):
            return None
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    del node.body[0]
        return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
    except (SyntaxError, ValueError, RecursionError):
        return None


# The checker and the generated program have separate PID, mount and network
# namespaces. Only bounded newline-delimited JSON goes across the pipes.
_LIMITS = """
import json, os, resource, sys
for name, limit in [('CPU', 2), ('AS', 256 << 20), ('FSIZE', 0), ('NOFILE', 32),
                    ('NPROC', 1), ('CORE', 0)]:
    resource.setrlimit(getattr(resource, 'RLIMIT_' + name), (limit, limit))
"""
_CANDIDATE = _LIMITS + """
wire = os.fdopen(os.dup(1), 'w', buffering=1)
null = os.open('/dev/null', os.O_WRONLY)
os.dup2(null, 1)
ns = {'__name__': 'solution'}
imports, code, entry = json.loads(sys.argv[1])
exec(imports, ns)
exec(code, ns)
for line in sys.stdin:
    args, kwargs = json.loads(line)
    answer = ns[entry](*args, **kwargs)
    wire.write(json.dumps(answer, allow_nan=False) + '\\n')
"""
_CHECKER = _LIMITS + """
import random
random.seed(0)
calls = 0
def call(*args, **kwargs):
    global calls
    calls += 1
    print(json.dumps([args, kwargs], allow_nan=False), flush=True)
    response = sys.stdin.buffer.readline(32769)
    if not response.endswith(b'\\n') or len(response) > 32768:
        raise ValueError('invalid response')
    return json.loads(response)
ns = {}
try:
    exec(sys.argv[2], ns)
    exec(sys.argv[1], ns)
    ns['check'](call)
except AssertionError:
    sys.exit(42)
except Exception:
    sys.exit(43)
sys.exit(41 if calls else 43)
"""


def sandbox_command():
    bwrap = shutil.which("bwrap")
    if not bwrap or not Path("/usr/bin/python3").is_file():
        raise RuntimeError("The grader requires bubblewrap and the system /usr/bin/python3.")
    cmd = [bwrap, "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--die-with-parent",
           "--new-session", "--clearenv", "--ro-bind", "/usr/bin/python3", "/usr/bin/python3"]
    for root in ("/usr/lib", "/usr/lib64", "/lib", "/lib64"):
        if Path(root).is_dir():
            cmd.extend(["--ro-bind", root, root])
    return cmd + ["--dev-bind", "/dev/null", "/dev/null", "--remount-ro", "/", "--chdir", "/",
                  "--", "/usr/bin/python3", "-I", "-S", "-B", "-u", "-c"]


def run_suite(case, code, tests, timeout=4.0):
    cmd = sandbox_command()
    payload = json.dumps([case["imports"], code, case["entry_point"]])
    started = time.monotonic()
    with subprocess.Popen(cmd + [_CANDIDATE, payload], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as worker:
        try:
            setup = case.get("checker_setup", case["imports"])
            with subprocess.Popen(cmd + [_CHECKER, tests, setup], stdin=worker.stdout,
                                  stdout=worker.stdin) as checker:
                worker.stdin.close()
                worker.stdout.close()
                try:
                    status = checker.wait(timeout=max(0.01, timeout - (time.monotonic() - started)))
                except subprocess.TimeoutExpired:
                    checker.kill()
                    return "timeout"
                if status == 41:
                    return "pass"
                if status == 42:
                    return "wrong_answer"
                if status == 43:
                    # A CPU-limited worker may have died while the checker waited.
                    return "execution_error"
                if any(status in (-sig, 128 + sig) for sig in (signal.SIGKILL, signal.SIGXCPU)):
                    return "timeout"
                raise RuntimeError(f"Sandbox checker failed to start or finish normally (status {status}).")
        finally:
            worker.kill()
