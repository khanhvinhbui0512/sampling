"""Atomic experiment artifacts and validation of finished grids."""

import json
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import PROTOCOL, unit_potentials
from .accounting import fidelity_budget
from .samplers import SMC_ARMS


REPO = Path(__file__).resolve().parents[3]
FIDELITY_SIDE = 10
FIDELITY_DRAWS = (0,)


def source_code_hash():
    runtime = Path(__file__).resolve().parent
    files = [path for path in runtime.glob("*.py") if not path.name.startswith("test_")]
    files.extend(runtime.glob("*.sh"))
    files.extend(runtime.glob("*.sbatch"))
    shared = ("algorithms/__init__.py", "algorithms/algorithm_utils.py", "algorithms/cars.py",
              "algorithms/config.py", "algorithms/diffusion_baselines.py", "algorithms/diversity.py",
              "algorithms/smc.py", "algorithms/tree_backtrack.py", "algorithms/vgb.py",
              "algorithms/vgb_candidates.py", "algorithms/vgb_momentum.py", "algorithms/vgb_terminal.py",
              "algorithms/vgb_tree.py", "algorithms/vgr.py", "maze/__init__.py", "maze/task.py", "maze/model.py")
    files.extend(REPO / "src" / name for name in shared)
    digest = sha256()
    for path in sorted(files):
        digest.update(path.relative_to(REPO).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


@contextmanager
def artifact_lock(path):
    with path.open("a") as stream:
        flock(stream.fileno(), LOCK_EX)
        yield


def prereg_hash():
    return sha256(Path(__file__).with_name("prereg.py").read_bytes()).hexdigest()


def fidelity_arms(manifest, potential):
    tuning = manifest["tuning"]
    if potential == "exact":
        return ("plugin", *SMC_ARMS, "vgb", "vgb_momentum")
    if potential in tuning["fidelity_potentials"]:
        return ("plugin", tuning["smc_primary"])
    return ()


DESCRIPTIVE_FIDELITY_ARMS = ("vgb", "vgb_momentum")


def paired_fidelity(fidelity):
    # Only streams that enter G0 or H-F decide whether a board is complete; VGB fidelity at V* is descriptive.
    dropped = {key[2] for key, row in fidelity.items()
               if not row["matched"] and key[1] not in DESCRIPTIVE_FIDELITY_ARMS}
    return {key: row for key, row in fidelity.items() if key[2] not in dropped}, dropped


def load_grid(inputs, *, fidelity=False):
    manifest = None
    rows = {}
    seen = set()
    folder = "fidelity" if fidelity else "units"
    for source in inputs:
        directory = source.parent.parent if source.is_file() else source
        candidate = read_json(directory / "manifest.json")
        if candidate.get("protocol") != PROTOCOL:
            raise ValueError(f"Expected a {PROTOCOL} result manifest in {directory}")
        if manifest is not None and manifest != candidate:
            raise ValueError(f"Result manifest differs: {source}")
        manifest = candidate
        paths = [source] if source.is_file() else sorted((directory / folder).glob("*.json"))
        if not paths:
            raise ValueError(f"No completed {folder} in {source}")
        for path in paths:
            result = read_json(path)
            unit = (result["board"], result["checkpoint"])
            if unit in seen:
                raise ValueError(f"Duplicate board-checkpoint {unit} in {path}")
            seen.add(unit)
            for row in result["rows"]:
                key = tuple(row[field] for field in ("potential", "arm", "board", "checkpoint", "draw"))
                if key in rows or key[2:4] != unit:
                    raise ValueError(f"Invalid or duplicate result {key} in {path}")
                if fidelity:
                    outputs = manifest["fidelity_outputs"]
                    reveals = row["counts"]["reveals"]
                    cap = fidelity_budget(row["horizon"], outputs)
                    matched = row["fidelity_n"] == outputs and row["stop"] == "outputs" and reveals < cap
                    if not 0 <= row["fidelity_n"] <= outputs or reveals > cap or row["matched"] != matched:
                        raise ValueError(f"Fidelity output count does not match the manifest for {key} in {path}")
                rows[key] = row
    units = {(entry["board"], checkpoint) for entry in manifest["boards"] for checkpoint in manifest["checkpoints"]
             if not fidelity or entry["side"] == FIDELITY_SIDE}
    draws = FIDELITY_DRAWS if fidelity else manifest["draws"]
    expected = {
        (spec["name"], arm, board, checkpoint, draw)
        for board, checkpoint in units
        for spec in unit_potentials(manifest, board, checkpoint)
        for arm in (fidelity_arms(manifest, spec["name"]) if fidelity else manifest["potential_arms"][spec["name"]])
        for draw in draws
    }
    missing, unexpected = expected - rows.keys(), rows.keys() - expected
    if missing or unexpected or units != seen:
        raise ValueError(f"Incomplete {folder}: {len(units - seen)} missing units, "
                         f"{len(missing)} missing rows, {len(unexpected)} unexpected rows. "
                         f"Examples: {sorted(missing | unexpected)[:4]}")
    return manifest, rows
