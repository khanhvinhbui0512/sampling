"""Maze sampling with approximate intermediate values and exact terminal grades."""


PROTOCOL = "maze-v3-r5"
BUDGET_MULTIPLIERS = (8, 32, 128)
FULL_DIAGNOSTIC_DRAWS = 256
FULL_FIDELITY_OUTPUTS = 512


def unit_potentials(manifest, board, checkpoint):
    timing = manifest.get("timing_unit")
    for spec in manifest["potentials"]:
        if (timing is None or spec["name"] != timing["potential"]
                or (board, checkpoint) == (timing["board"], timing["checkpoint"])):
            yield spec
