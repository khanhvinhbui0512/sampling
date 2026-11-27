"""Prepare the HumanEval and sanitized MBPP test cases for the sandbox."""

import ast
import doctest
import gzip
import json
import re
import textwrap

from .grading import PUBLIC, public_inputs, run_suite


def public_assertions(prompt, entry):
    """Recognize literal prompt examples. Never consult the official tests for HumanEval."""
    examples = []
    try:
        for example in doctest.DocTestParser().get_examples(prompt):
            examples.append((example.source.strip(), example.want.strip()))
    except ValueError:
        pass
    for line in prompt.splitlines():
        pair = re.split(r"\s*(?:==>|=>|->|==|➞|→)\s*", line.strip(), maxsplit=1)
        if len(pair) == 2:
            examples.append(pair)
    assertions = []
    for source, expected in examples:
        try:
            call = ast.parse(source.removeprefix(">>> ").strip(), mode="eval").body
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == entry):
                continue
            for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                ast.literal_eval(arg)
            value = ast.literal_eval(expected)
        except (SyntaxError, ValueError):
            continue
        call.func.id = "candidate"
        assertions.append(f"assert {ast.unparse(call)} == {value!r}")
    return list(dict.fromkeys(assertions))


def suite(lines):
    return "def check(candidate):\n" + textwrap.indent("\n".join(lines), "    ")


def human_case(record):
    entry = record["entry_point"]
    prompt = record["prompt"]
    body = ast.parse(prompt).body
    imports = [ast.unparse(n) for n in body if isinstance(n, (ast.Import, ast.ImportFrom))]
    statement = next((ast.get_docstring(n) for n in body if isinstance(n, ast.FunctionDef) and n.name == entry), None)
    pilot = PUBLIC.get(record["task_id"])
    assertions = pilot[1] if pilot else public_assertions(statement or prompt, entry)
    return dict(task_id=record["task_id"], entry_point=entry, imports="\n".join(imports), prompt=prompt,
                checker_setup=prompt,
                reference=prompt + record["canonical_solution"], test=record["test"],
                public_test=suite(assertions) if assertions else None)


def mbpp_case(record):
    tests = record["test_list"]
    functions = {n.name for n in ast.parse(record["code"]).body if isinstance(n, ast.FunctionDef)}
    targets = {n.id for n in ast.walk(ast.parse("\n".join(tests))) if isinstance(n, ast.Name)}
    entries = functions & targets
    if len(entries) != 1 or len(tests) < 2:
        raise ValueError("expected one function under test and separate public and held-out assertions")
    entry, = entries
    imports = "\n".join(record.get("test_imports") or [])
    setup = record.get("test_setup_code") or ""
    def checks(assertions):
        return "\n".join([imports, setup, suite([f"{entry} = candidate", *assertions])])
    # Only the first published example goes in the prompt and guide.
    prompt = f"{record['prompt']}\nDefine {entry}.\n{imports}\n{setup}\nExample:\n{tests[0]}"
    return dict(task_id=f"MBPP/{record['task_id']}", entry_point=entry, imports=imports, prompt=prompt,
                reference=record["code"], test=checks(tests), public_test=checks(tests[:1]))


def source_records(human_path, mbpp_path):
    opener = gzip.open if human_path.suffix == ".gz" else open
    with opener(human_path, "rt", encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
        human = {r["task_id"]: r for r in rows}
    expected = [f"HumanEval/{i}" for i in range(164)]
    if len(rows) != len(expected) or set(human) != set(expected):
        raise ValueError("Expected all 164 official HumanEval IDs.")
    mbpp = json.loads(mbpp_path.read_text())
    ids = [r["task_id"] for r in mbpp]
    if len(ids) != 257 or len(set(ids)) != len(ids) or not all(11 <= i <= 510 for i in ids):
        raise ValueError("Expected the 257 sanitized MBPP test IDs (within 11..510).")
    return [(key, human[key]) for key in expected] + [
        (f"MBPP/{r['task_id']}", r) for r in sorted(mbpp, key=lambda r: r["task_id"])]


def preflight(task_id, record):
    """An infrastructure error fails the shard. A reference incompatibility excludes one task."""
    try:
        case = human_case(record) if task_id.startswith("HumanEval/") else mbpp_case(record)
    except (ValueError, SyntaxError) as exc:
        return None, {"exclusion": str(exc)}
    reference = case.pop("reference")
    official = run_suite(case, reference, case["test"])
    if official != "pass":
        return None, {"exclusion": f"official reference: {official}"}
    public = "no literal example"
    if case["public_test"]:
        public = run_suite(public_inputs(case), reference, case["public_test"])
        if public != "pass":
            # Only prompt-derived HumanEval examples can be lost in translation.
            if task_id.startswith("MBPP/"):
                return None, {"exclusion": f"public reference: {public}"}
            case["public_test"] = None
    return case, {"official_reference": official, "public_reference": public}
