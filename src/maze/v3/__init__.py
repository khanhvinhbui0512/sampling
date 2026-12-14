"""Maze sampling with approximate intermediate values and exact terminal grades."""


PROTOCOL = "maze-v3-r4"


def unit_potentials(manifest, board, checkpoint):
    timing = manifest.get("timing_unit")
    for spec in manifest["potentials"]:
        if (timing is None or spec["name"] != timing["potential"]
                or (board, checkpoint) == (timing["board"], timing["checkpoint"])):
            yield spec
