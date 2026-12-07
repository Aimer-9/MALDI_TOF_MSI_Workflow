"""Shared named path arguments with support for existing positional commands."""

from pathlib import Path


def path_arguments(parser, fields):
    """Add positional and named forms for the same ordered inputs."""
    for name, option in fields.items():
        parser.add_argument(name, type=Path, nargs="?")
        parser.add_argument(option, type=Path, dest=f"named_{name}")


def resolve_paths(parser, args, fields, optional=()):
    for name in fields:
        named=getattr(args,f"named_{name}")
        positional=getattr(args,name)
        if named is not None and positional is not None and named!=positional:
            parser.error(f"Conflicting paths for {fields[name]}")
        setattr(args,name,named or positional)
        delattr(args,f"named_{name}")
        if getattr(args,name) is None and name not in optional:
            parser.error(f"Supply {fields[name]}")
    return args


def audit_file(path):
    return path/"peak_index.tsv" if path.is_dir() else path


def qc_pass(row):
    return row.get("qc_flag", "exclude" if row.get("review_flags") else "pass")=="pass"


def apparent_shortlist(row):
    return row.get("in_shortlist",row.get("prioritize_for_manual_review","False")).lower() in {"true","1"}


def validate_manifest_design(manifest, path):
    from .tables import read_table

    keys=("specimen_id","condition","batch")
    design={}
    for row in read_table(path):
        aid=row["acquisition_id"]
        if aid in design or any(not row[key] for key in keys):
            raise ValueError(f"{path}: incomplete or duplicate design for {aid}")
        design[aid]=tuple(row[key] for key in keys)
    observed={row["acquisition_id"]:tuple(row[key] for key in keys) for row in manifest}
    if observed!=design:
        raise ValueError("Verified design differs from the run manifest. Regenerate the quantitative run with this design.")


def read_normalization(run_summary, path=None, method=None):
    import json

    values=json.loads(run_summary.read_text())
    if path is not None:
        values["selected_normalization"]=json.loads(path.read_text())["selected_method"]
    if method is not None:
        values["selected_normalization"]=method
    return values


def photo_registration_file(path):
    if path.is_dir():
        candidate=path/"PHOTO_REGISTRATION.json"
        return candidate if candidate.exists() else path/"summary.json"
    return path
