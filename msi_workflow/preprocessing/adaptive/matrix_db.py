"""Formula-based matrix ion references and stripping masses."""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from math import isfinite
import re

import numpy as np

from ..anchors import nearest_index

# NIST representative isotope masses and abundances. Entries for M+1 carry
# the light and heavy abundances needed to condition on one substitution.
LIGHT = {"H":1.00782503223, "C":12., "N":14.00307400443, "O":15.99491461957,
         "S":31.9720711744, "Na":22.9897692820, "K":38.9637064864, "Cl":34.968852682,
         "P":30.97376199842}
SINGLE_SUBSTITUTION = {
    "H":(2.01410177812,.999885,.000115), "C":(13.00335483507,.9893,.0107),
    "N":(15.00010889888,.99636,.00364), "O":(16.99913175650,.99757,.00038),
    "S":(32.9714589098,.9499,.0075), "K":(39.963998166,.932581,.000117),
}
ELECTRON = .000548579909
CARBON_13_SHIFT = SINGLE_SUBSTITUTION["C"][0]-LIGHT["C"]
CHLORINE_37_SHIFT = 36.965902602-LIGHT["Cl"]
BASE_FORMULA = {"DHB":"C7H6O4", "CHCA":"C10H7NO3", "9-AA":"C13H10N2",
                "NEDC":"C12H14N2", "DAN":"C10H10N2", "Norharmane":"C11H8N2"}
DEFAULT_POLARITY = {"DHB":"positive", "CHCA":"positive", "9-AA":"negative",
                    "NEDC":"negative", "Norharmane":"negative"}
MATRIX_LOW, MATRIX_HIGH = 100., 500.
FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)([1-9]\d*)?")
M_PLUS_2 = re.compile(r"M\s*\+\s*2(?:\s|\]|\)|$)", re.IGNORECASE)


def formula_counts(formula):
    counts=Counter()
    offset=0
    for match in FORMULA_TOKEN.finditer(formula):
        element,count=match.groups()
        if element not in LIGHT or match.start()!=offset:
            raise ValueError(f"Unsupported elemental formula: {formula}")
        offset=match.end()
        counts[element]+=int(count or 1)
    if not counts or offset!=len(formula):
        raise ValueError(f"Unsupported elemental formula: {formula}")
    return counts


def monoisotopic_mz(counts,charge):
    if not isinstance(charge,int) or isinstance(charge,bool) or not charge:
        raise ValueError("Ion charge must be a nonzero integer")
    return (sum(LIGHT[e]*n for e,n in counts.items())-charge*ELECTRON)/abs(charge)


def compute_exact_m1_mz(formula: str, charge: int):
    """Return the centroid of the unresolved, natural-abundance M+1 envelope."""
    counts=formula_counts(formula)
    base=monoisotopic_mz(counts,charge)
    total_weight=total_shift=0.
    for element,(mass,light,heavy) in SINGLE_SUBSTITUTION.items():
        weight=counts[element]*heavy/light
        total_weight+=weight
        total_shift+=weight*(mass-LIGHT[element])
    return base+total_shift/(total_weight*abs(charge)) if total_weight else None


BASE_MASS = {name:sum(LIGHT[e]*n for e,n in formula_counts(formula).items())
             for name,formula in BASE_FORMULA.items()}


@dataclass(frozen=True)
class MatrixIon:
    ion_name: str
    theoretical_mz: float
    polarity: str
    use_for_calibration: bool
    formula: str = ""
    charge: int | None = None
    theoretical_m1_mz: float | None = None
    chlorine_37_mz: float | None = None


def matrix_ion(name,mass,mode,eligible,formula,charge):
    m1=chlorine=None
    if formula:
        counts=formula_counts(formula)
        calculated=monoisotopic_mz(counts,charge)
        if abs(calculated-mass)*1e6>10*mass:
            raise ValueError(f"Matrix formula and monoisotopic m/z disagree: {name}")
        envelope=compute_exact_m1_mz(formula,charge)
        m1=mass+(envelope-calculated) if envelope is not None else None
        if counts["Cl"]:
            chlorine=mass+CHLORINE_37_SHIFT/abs(charge)
    return MatrixIon(name,mass,mode,eligible and not M_PLUS_2.search(name),formula,charge,m1,chlorine)


def matrix_library(matrix_type=None,whitelist=None,polarity=None):
    if not matrix_type and whitelist is None:
        return []
    if whitelist is not None:
        with whitelist.open(newline="",encoding="utf-8-sig") as stream:
            reader=csv.DictReader(stream)
            if not {"ion_name","theoretical_mz","polarity","use_for_calibration"}.issubset(reader.fieldnames or []):
                raise ValueError("Matrix CSV requires ion_name, theoretical_mz, polarity, use_for_calibration")
            ions=[]
            for row in reader:
                state=row["use_for_calibration"].strip().lower()
                mode=row["polarity"].strip().lower()
                name=row["ion_name"].strip()
                mass=float(row["theoretical_mz"])
                if state not in {"true","false","1","0"} or mode not in {"negative","positive"} or not name or not isfinite(mass) or mass<=0:
                    raise ValueError(f"Invalid matrix whitelist entry at CSV line {reader.line_num}")
                charge=int(row.get("charge") or (1 if mode=="positive" else -1))
                if not charge or (charge>0)!=(mode=="positive"):
                    raise ValueError(f"Wrong charge for polarity at matrix CSV line {reader.line_num}")
                if mode==polarity:
                    ions.append(matrix_ion(name,mass,mode,state in {"true","1"},
                                           (row.get("formula") or "").strip(),charge))
    else:
        mode=polarity or DEFAULT_POLARITY.get(matrix_type)
        if mode not in {"negative","positive"}:
            raise ValueError("Supply an explicit acquisition polarity for DAN")
        base=formula_counts(BASE_FORMULA[matrix_type])
        ions=[]
        charge=1 if mode=="positive" else -1
        adducts=(("+H","H",1),("+Na","Na",1),("+K","K",1)) if charge>0 else (("-H","H",-1),("+Cl","Cl",1))
        for n in (1,2,3):
            molecule="M" if n==1 else f"{n}M"
            for label,element,delta in adducts:
                counts=Counter({e:c*n for e,c in base.items()})
                counts[element]+=delta
                suffix="+" if charge>0 else "-"
                for fragment in (False,True) if matrix_type in {"DHB","CHCA"} else (False,):
                    if fragment:
                        counts["H"]-=2
                        counts["O"]-=1
                    formula="".join(e+(str(c) if c>1 else "") for e,c in counts.items() if c)
                    mass=monoisotopic_mz(counts,charge)
                    loss="-H2O" if fragment else ""
                    ions.append(matrix_ion(f"{matrix_type} [{molecule}{label}{loss}]{suffix}",mass,mode,
                                           not fragment and MATRIX_LOW<=mass<=MATRIX_HIGH,formula,charge))
    if not ions:
        raise ValueError("Matrix library has no entries for the requested polarity")
    ions.sort(key=lambda ion:ion.theoretical_mz)
    masses=[ion.theoretical_mz for ion in ions]
    if len(set(masses))!=len(masses):
        raise ValueError("Matrix masses must be unique within a polarity")
    return ions


def stripping_masses(ions):
    return np.unique([mass for ion in ions for mass in
                      (ion.theoretical_mz,ion.theoretical_m1_mz,ion.chlorine_37_mz) if mass is not None])


def matrix_overlap(query,masses,ppm):
    query,masses=np.asarray(query),np.asarray(masses)
    if not len(masses):
        return np.zeros(np.shape(query),dtype=bool)
    nearest=masses[nearest_index(masses,query)]
    return abs(query-nearest)*1e6<=ppm*nearest
