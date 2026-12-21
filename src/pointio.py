"""Shared I/O: find the data folder, list split files, read point clouds.

Supported formats: binary PLY (read with a memory map, no extra library) and
LAS/LAZ (via laspy). Files are only read, never modified.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")
POINT_EXTENSIONS = (".ply", ".las", ".laz")

# Rail3D class names, from the "Classes typology" section of
# https://github.com/akharroubi/Rail3D (labels 1..9). Label 0 is not listed
# there; if it appears we report it as "unlabelled/other".
RAIL3D_CLASSES = {
    0: "unlabelled/other (not in README)",
    1: "Ground",
    2: "Vegetation",
    3: "Rail",
    4: "Poles",
    5: "Wires",
    6: "Signalling",
    7: "Fence",
    8: "Installation",
    9: "Building",
}

RAIL_LABEL = 3

# Field names that may hold the semantic label, in order of preference.
LABEL_FIELD_CANDIDATES = ("scalar_Classification", "classification", "label", "class")


# Outputs of Step 2+ (a new folder; the original split folders are never touched).
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"


# --------------------------------------------------------------------------- #
# Locating the data
# --------------------------------------------------------------------------- #
def find_data_dir() -> Path:
    """Return the folder that holds train/, validation/ and test/.

    Order: $RAIL3D_DATA_DIR, then <project>/data, then the project root itself.
    """
    env = os.environ.get("RAIL3D_DATA_DIR")
    candidates = [Path(env)] if env else []
    candidates += [PROJECT_ROOT / "data", PROJECT_ROOT]
    for c in candidates:
        if any((c / s).is_dir() for s in SPLITS):
            return c
    raise FileNotFoundError(f"No split folders found in any of: {candidates}")


def list_split_files(data_dir: Path) -> dict[str, list[Path]]:
    out = {}
    for split in SPLITS:
        d = data_dir / split
        out[split] = sorted(p for p in d.glob("*") if p.suffix.lower() in POINT_EXTENSIONS) if d.is_dir() else []
    return out


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


@dataclass
class PlyHeader:
    fmt: str
    n_vertex: int
    dtype: np.dtype
    data_offset: int
    comments: list[str] = field(default_factory=list)


def read_ply_header(path: Path) -> PlyHeader:
    """Parse a PLY header. Supports one 'vertex' element with scalar properties."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a PLY file")
        fmt, n_vertex, props, comments, current = None, None, [], [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: header has no end_header")
            tok = line.decode("ascii", "replace").strip().split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] in ("comment", "obj_info"):
                comments.append(" ".join(tok[1:]))
            elif tok[0] == "element":
                current = tok[1]
                if current == "vertex":
                    n_vertex = int(tok[2])
            elif tok[0] == "property" and current == "vertex":
                if tok[1] == "list":
                    raise ValueError(f"{path}: list properties on vertices are not supported")
                props.append((tok[2], PLY_TYPES[tok[1]]))
            elif tok[0] == "end_header":
                offset = f.tell()
                break
    endian = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(fmt)
    if endian is None:
        raise ValueError(f"{path}: PLY format '{fmt}' not supported (only binary)")
    dtype = np.dtype([(n, endian + t) for n, t in props])
    return PlyHeader(fmt, n_vertex, dtype, offset, comments)


def load_points(path: Path) -> tuple[np.ndarray, dict[str, str], list[str]]:
    """Return (structured array, {field: dtype}, header comments).

    PLY files are memory-mapped: the OS reads pages on demand, so a 400 MB
    file does not need to fit in RAM all at once.
    """
    suffix = path.suffix.lower()
    if suffix == ".ply":
        h = read_ply_header(path)
        arr = np.memmap(path, dtype=h.dtype, mode="r", offset=h.data_offset, shape=(h.n_vertex,))
        return arr, {n: str(h.dtype[n].newbyteorder("=")) for n in h.dtype.names}, h.comments
    if suffix in (".las", ".laz"):
        import laspy

        las = laspy.read(path)
        names = list(las.point_format.dimension_names)
        cols = {n: np.asarray(las[n]) for n in names}
        # laspy gives scaled x/y/z as float64 via lowercase names.
        for c in ("x", "y", "z"):
            cols[c] = np.asarray(getattr(las, c))
        names = ["x", "y", "z"] + [n for n in names if n not in ("X", "Y", "Z")]
        arr = np.rec.fromarrays([cols[n] for n in names], names=names)
        return arr, {n: str(arr.dtype[n]) for n in names}, [f"LAS {las.header.version}"]
    raise ValueError(f"Unsupported file type: {path}")


def get_label_field(arr: np.ndarray) -> str | None:
    lower = {n.lower(): n for n in arr.dtype.names}
    for c in LABEL_FIELD_CANDIDATES:
        if c.lower() in lower:
            return lower[c.lower()]
    return None
