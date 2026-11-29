"""The workflow transforms coordinates without PROJ's network grids, so shapes do not depend on PROJ's cache."""

import os
import re
import subprocess
import sys
from pathlib import Path

SNAKEFILE = Path(__file__).resolve().parents[2] / "Snakefile"
# a substation on the TX/OK border, 0.14 m outside Collingsworth County with a network grid applied
POINT = (-100.000385769575, 35.1753910003511)


def test_snakefile_switches_proj_network_off():
    text = SNAKEFILE.read_text(encoding="utf-8")
    assert re.search(r'^os\.environ\["PROJ_NETWORK"\] = "OFF"$', text, flags=re.MULTILINE)


def test_nad83_to_wgs84_is_the_identity_without_network():
    """With PROJ_NETWORK=OFF the county shapes keep their NAD83 coordinates, whatever PROJ has cached."""
    code = (
        f"from pyproj import Transformer; print(*Transformer.from_crs(4269, 4326, always_xy=True).transform{POINT!r})"
    )
    env = {**os.environ, "PROJ_NETWORK": "OFF"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    x, y = map(float, out.stdout.split())
    assert (x, y) == POINT
