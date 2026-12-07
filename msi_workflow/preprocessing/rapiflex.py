"""Read the calibrated flexImaging profile cache, not the .d/MCF container.

The offset-table layout is documented in the open-source Thyra Rapiflex reader.
"""
import csv
import re
import struct
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


class Acquisition:
    """An acquisition and its validated spatial index."""

    def __init__(self, path):
        self.path = Path(path)
        self.id = self.path.stem
        self.info = dict(
            line.split(": ", 1)
            for line in self.path.with_name(self.id + "_info.txt").read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ": " in line
        )
        self.pitch = tuple(float(x) for x in self.info["Raster"].split(","))
        mass_start = float(self.info["Mass Start"])
        mass_end = float(self.info["Mass End"])
        if len(self.pitch) != 2 or min(self.pitch) <= 0 or not 0 < mass_start < mass_end:
            raise ValueError(f"{self.id}: invalid raster or mass range")
        with self.path.open("rb") as handle:
            header_size, _, x0, y0, width, height, bins, *_ = struct.unpack(
                "<12I", handle.read(48)
            )
            data_start = header_size + 4 * width * height
            if (
                header_size != 48 or width < 1 or height < 1 or bins < 2
                or bins != int(self.info["DataPoints"])
                or data_start > self.path.stat().st_size
            ):
                raise ValueError(f"{self.id}: inconsistent flexImaging header")
            offsets = np.fromfile(handle, dtype="<u4", count=width * height)
        slots = np.flatnonzero(offsets >= data_start)
        spots = offsets[slots].astype("int64")
        if len(spots) != int(self.info["Number of Spots"]) or not len(spots):
            raise ValueError(f"{self.id}: offset count disagrees with acquisition metadata")
        order = np.argsort(spots)
        self.offsets = spots[order]
        if (
            np.any(np.diff(self.offsets) < 4 * bins)
            or self.offsets[-1] + 4 * bins > self.path.stat().st_size
        ):
            raise ValueError(f"{self.id}: spectra overlap or extend past end of file")
        slots = slots[order]
        self.x = slots % width + x0
        self.y = slots // width + y0
        self.bins = bins
        self.mass = np.linspace(mass_start, mass_end, bins)
        poslog = self.path.with_name(self.id + "_poslog.txt")
        log_coords = [(int(x), int(y)) for x, y in re.findall(
            r"\bR\d+X(\d+)Y(\d+)\b", poslog.read_text()
        )]
        log_order = {coord: i for i, coord in enumerate(log_coords)}
        if len(log_coords) != len(log_order) or set(zip(self.x, self.y)) != set(log_order):
            raise ValueError(f"{self.id}: DAT coordinates disagree with position log")
        self.scan_order = np.array([log_order[xy] for xy in zip(self.x, self.y)])
        mis = self.path.with_suffix(".mis")
        self.image = ""
        if mis.is_file():
            self.image = ElementTree.parse(mis).getroot().findtext("ImageFile") or ""

    def blocks(self, block_size=48):
        """Yield rows in offset order without allocating a full acquisition."""
        payload = np.memmap(self.path, mode="r", dtype=np.uint8)
        for start in range(0, len(self.offsets), block_size):
            offsets = self.offsets[start : start + block_size]
            count = len(offsets)
            if count == 1 or np.all(np.diff(offsets) == 4 * self.bins):
                spectra = np.ndarray(
                    (count, self.bins), dtype="<f4", buffer=payload, offset=int(offsets[0])
                ).copy()
            else:
                spectra = np.array([
                    np.ndarray(self.bins, dtype="<f4", buffer=payload, offset=int(offset))
                    for offset in offsets
                ])
            yield slice(start, start + count), spectra

    def roi_labels(self, labels):
        """Return a label per acquired pixel. An empty label excludes a pixel."""
        if labels is None:
            return np.full(len(self.x), "acquired_pixels")
        unexpected = set(labels) - set(zip(self.x, self.y))
        if unexpected:
            raise ValueError(f"{self.id}: ROI contains {len(unexpected)} unknown coordinates")
        return np.array([labels.get(xy, "") for xy in zip(self.x, self.y)])


def read_roi_files(directory):
    if directory is None:
        return {}
    output = {}
    for path in directory.glob("*.tsv"):
        with path.open(newline="") as handle:
            rows = csv.DictReader(handle, delimiter="\t")
            if not {"x", "y", "roi"}.issubset(rows.fieldnames or []):
                raise ValueError(f"{path}: expected x, y and roi")
            labels = {}
            for row in rows:
                key = int(row["x"]), int(row["y"])
                if key in labels:
                    raise ValueError(f"{path}: duplicate ROI coordinate {key}")
                labels[key] = row["roi"].strip()
        output[path.stem] = labels
    return output
