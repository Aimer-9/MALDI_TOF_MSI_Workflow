"""Common tab-separated MSI artifacts."""


import csv


def write_table(path, headings, rows):
    with path.open("w", newline="") as out:
        writer = csv.writer(out, delimiter="\t")
        writer.writerow(headings)
        writer.writerows(rows)


def read_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))



def match_key(value):
    return round(float(value), 6)



def roi_by_acquisition(path):
    groups={}
    for row in read_table(path):
        aid=row["acquisition_id"]
        key=float(row["x"]),float(row["y"])
        group=groups.setdefault(aid,{})
        label=row.get("is_on_tissue","").strip().lower()
        if key in group or label not in {"","true","false","1","0"}:
            raise ValueError(f"{path}: duplicate coordinate or invalid tissue label for {aid}")
        group[key]=(row["roi"],None if not label else label in {"true","1"})
    return groups


def acquisition_rois(acq, mapping):
    grid=list(zip(acq.x,acq.y))
    physical=list(zip(acq.x*acq.pitch[0],acq.y*acq.pitch[1]))
    if set(mapping).issubset(grid):
        labels=grid
    elif set(mapping).issubset(physical):
        labels=physical
    else:
        raise ValueError(f"{acq.id}: ROI coordinates do not match the native raster")
    return [mapping.get(key,("",None)) for key in labels]
