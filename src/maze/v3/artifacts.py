"""Atomic experiment artifacts and validation of finished grids."""

import json
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import PROTOCOL, unit_potentials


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
    if potential not in {"exact", *manifest["tuning"]["fidelity_potentials"]}:
        return ()
    return tuple(arm for arm in manifest["potential_arms"][potential]
                 if arm in {"plugin", "smc4", "smc16", "smc64", "vgb", "vgb_momentum", "cars_terminal"})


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
                    if not 0 <= row["fidelity_n"] <= outputs or row["matched"] != (row["fidelity_n"] == outputs):
                        raise ValueError(f"Fidelity output count does not match the manifest for {key} in {path}")
                rows[key] = row
    units = {(entry["board"], checkpoint) for entry in manifest["boards"] for checkpoint in manifest["checkpoints"]}
    expected = {
        (spec["name"], arm, board, checkpoint, draw)
        for board, checkpoint in units
        for spec in unit_potentials(manifest, board, checkpoint)
        for arm in (fidelity_arms(manifest, spec["name"]) if fidelity else manifest["potential_arms"][spec["name"]])
        for draw in manifest["draws"]
    }
    missing, unexpected = expected - rows.keys(), rows.keys() - expected
    if missing or unexpected or units != seen:
        raise ValueError(f"Incomplete {folder}: {len(units - seen)} missing units, "
                         f"{len(missing)} missing rows, {len(unexpected)} unexpected rows. "
                         f"Examples: {sorted(missing | unexpected)[:4]}")
    return manifest, rows
