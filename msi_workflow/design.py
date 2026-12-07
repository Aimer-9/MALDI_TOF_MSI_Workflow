"""Load and validate condition, specimen, and batch labels."""


import csv
import re


def inferred_group(acquisition_id):
    match = re.search(r"-(IFNa|MX)-\d+$", acquisition_id, re.IGNORECASE)
    return {"ifna": "IFNa", "mx": "MX"}.get(match.group(1).lower(), "") if match else ""


def read_design(path, acquisitions):
    if path is None:
        return {a.id: ("", inferred_group(a.id), "") for a in acquisitions}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        keys = ("acquisition_id", "specimen_id", "condition", "batch")
        if not set(keys).issubset(reader.fieldnames or []):
            raise ValueError("Design must contain acquisition_id, specimen_id, condition, batch")
        design = {}
        for row in reader:
            aid, specimen, condition, batch = (row[k].strip() for k in keys)
            if not all((aid, specimen, condition, batch)) or aid in design:
                raise ValueError("Missing or duplicate design entry")
            design[aid] = specimen, condition, batch
    if set(design) != {a.id for a in acquisitions}:
        raise ValueError("Design acquisitions disagree with raw acquisitions")
    for specimen, _, _ in design.values():
        if len({(g, b) for s, g, b in design.values() if s == specimen}) != 1:
            raise ValueError("This analysis supports one condition and batch per specimen")
    return design
