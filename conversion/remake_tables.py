"""Repair published Gemma 4 full RoPE tables in a new directory."""

import argparse
from pathlib import Path

import numpy as np
import torch


def read(path, min_rows):
    with path.open("rb") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(f"{path}: expected NumPy v1")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        if (len(shape) != 2 or shape[0] < max(2, min_rows) or shape[1] != 512
                or fortran or dtype != "<f2" or path.stat().st_size != f.tell() + shape[0] * 1024):
            raise ValueError(f"{path}: expected at least {min_rows} C-order rows of 512 little-endian halves")
    a = np.load(path, allow_pickle=False)
    if not np.isfinite(a).all() or not np.array_equal(a[:, :256], a[:, 256:]):
        raise ValueError(f"{path}: expected finite, duplicated halves")
    return a.reshape(-1, 2, 256)


def remake(source, dest, min_rows):
    names = ("cos_full.npy", "sin_full.npy")
    old = [read(source / name, min_rows) for name in names]
    if old[0].shape != old[1].shape:
        raise ValueError("Cosine and sine must have matching shapes")

    # Check all active positions independently of the converter before preserving their bytes.
    inv = 1.0 / (1_000_000.0 ** (torch.arange(0, 128, 2).float() / 512))
    angles = torch.arange(len(old[0])).float()[:, None] * inv
    for name, a, trig in zip(names, old, (torch.cos, torch.sin)):
        ref = trig(angles).half().numpy()
        lo = np.nextafter(ref, np.float16(-np.inf))
        hi = np.nextafter(ref, np.float16(np.inf))
        if np.any((a[:, 0, :64] < lo) | (a[:, 0, :64] > hi)):
            raise ValueError(f"{name}: active pairs differ by more than one FP16 step")

    dest.mkdir(parents=True)
    for name, a, identity in zip(names, old, (1, 0)):
        fixed = a.copy()
        fixed[:, :, 64:] = identity
        with (dest / name).open("xb") as f:
            np.save(f, fixed.reshape(-1, 512))
        saved = read(dest / name, min_rows)
        if (saved[:, :, :64].tobytes() != a[:, :, :64].tobytes()
                or not np.all(saved[:, :, 64:] == identity)):
            raise RuntimeError(f"{name}: failed reload check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to FOLDER/fixed")
    parser.add_argument("--min-rows", type=int, required=True, help="Required context length")
    args = parser.parse_args()
    remake(args.folder, args.output or args.folder / "fixed", args.min_rows)
