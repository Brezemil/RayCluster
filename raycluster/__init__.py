"""RayCluster: 3D photogrammetric raycasting, DBSCAN clustering, and 2D-vs-3D evaluation."""

from __future__ import annotations

import os
import sys

# Prevent roaming user site-packages from shadowing Pixi / Conda packages.
os.environ.setdefault("PYTHONNOUSERSITE", "1")
sys.path[:] = [
    p
    for p in sys.path
    if "appdata\\roaming\\python" not in p.lower()
    and "appdata/roaming/python" not in p.lower()
    and ".local/lib/python" not in p.lower()
]

__version__ = "0.1.0"
