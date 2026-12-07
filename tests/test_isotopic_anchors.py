"""Regression tests for formula-based hybrid calibration and isotope removal."""
import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from msi_workflow.tables import read_table
from msi_workflow.preprocessing.centroids import EVENT
from msi_workflow.preprocessing.adaptive.anchors import ISOTOPE, isotope_promotion, isotope_quality
from msi_workflow.preprocessing.adaptive.diagnostics import export_h5ad
from msi_workflow.preprocessing.adaptive.inputs import Section
from msi_workflow.preprocessing.adaptive.kde_gradient import retained_tracks
from msi_workflow.preprocessing.adaptive.matrix_anchors import matrix_isotope_library, matrix_observations
from msi_workflow.preprocessing.adaptive.matrix_db import (
    CARBON_13_SHIFT, CHLORINE_37_SHIFT, compute_exact_m1_mz, matrix_library,
    matrix_overlap, stripping_masses,
)
from msi_workflow.preprocessing.adaptive.run_pipeline import main


def fixture(name, matrix, endogenous, tissue=True):
    pixels=np.arange(150)
    x,y=(pixels%15)*100.,(pixels//15)*100.
    on=pixels>=60
    shift=(4.5+.00035*x+.00025*y+np.sin(pixels/10)*.11)*1e-6
    intensity=50.+pixels%11
    events=[]
    for ion in matrix:
        height=intensity.copy()
        height[5]=600
        events.extend((p,ion.theoretical_mz*(1+shift[p]),height[p],30,80) for p in pixels)
        events.extend((p,ion.theoretical_m1_mz*(1+shift[p]),.2*intensity[p],18,80) for p in pixels)
    for mass in endogenous:
        events.extend((p,mass*(1+shift[p]),intensity[p],27,80) for p in pixels[on])
        events.extend((p,(mass+CARBON_13_SHIFT)*(1+shift[p]),.2*intensity[p],17,80) for p in pixels[on])
    data=np.array(events,dtype=EVENT)
    data.sort(order=("pixel","mz"))
    return Section(name,x,y,np.full(len(pixels),250.),on if tissue else None,data,.013,(100,1100))


class IsotopeAnchorsTest(unittest.TestCase):
    def test_exact_envelopes(self):
        # Expected centroids from singly substituted isotopologues, calculated
        # with isotopologue probabilities relative to the monoisotopic ion.
        for formula,expected in (("C7H7O4",156.03728694),("C10H8NO3",191.05305388)):
            self.assertLess(abs(compute_exact_m1_mz(formula,1)-expected)*1e6/expected,.1)
        for name in ("DHB","CHCA","9-AA","NEDC","DAN","Norharmane"):
            ions=matrix_library(name,polarity="negative")
            self.assertTrue(all(ion.theoretical_m1_mz for ion in ions if ion.use_for_calibration))
        self.assertAlmostEqual(compute_exact_m1_mz("C6H12O6",2)*2+3*.000548579909,
                               compute_exact_m1_mz("C6H12O6",-1))

    def test_fallback_and_chlorine_stripping(self):
        ions=matrix_library("DAN",polarity="negative")
        parent=ions[0]
        lib,families=matrix_isotope_library([parent])
        self.assertEqual(len(lib),2)
        section=fixture("one",[parent],[])
        section.broadened=(section.events["pixel"]==12)&(section.events["height"]>30)
        observations,_,fallback=matrix_observations(section,None,lib,families=families,return_fallback=True)
        for pixel in (5,12):
            self.assertEqual(observations["anchor"][observations["pixel"]==pixel].tolist(),[1])
            self.assertTrue(fallback["rescued"][fallback["pixel"]==pixel].item())
        self.assertTrue(fallback["saturated"][fallback["pixel"]==5].item())
        self.assertTrue(fallback["broadened"][fallback["pixel"]==12].item())
        missing=fixture("unknown",[parent],[],tissue=False)
        self.assertFalse(len(matrix_observations(missing,None,lib,families=families)[0]))

        chlorine=next(ion for ion in ions if ion.chlorine_37_mz)
        self.assertAlmostEqual(chlorine.chlorine_37_mz-chlorine.theoretical_mz,CHLORINE_37_SHIFT)
        anchors,_=matrix_isotope_library(ions)
        self.assertFalse(any(np.isclose(ion.theoretical_mz,chlorine.chlorine_37_mz,atol=1e-7,rtol=0)
                             for ion in anchors))
        refs=[parent.theoretical_mz,parent.theoretical_m1_mz,chlorine.chlorine_37_mz,600.]
        data=np.array([(0,m,25.,25.,50.) for m in refs],dtype=EVENT)
        kept,tracks=retained_tracks(section,None,None,data,stripping_masses(ions))
        np.testing.assert_equal(kept["mz"],[600.])
        self.assertEqual(len(tracks[0]),len(tracks[1]))

    def test_endogenous_gates(self):
        data=np.zeros(20,dtype=ISOTOPE)
        data["snr"],data["isolated"],data["parent_snr"]=17,True,25
        ref=760.+CARBON_13_SHIFT
        data["guide"],data["spacing"]=ref,CARBON_13_SHIFT
        self.assertTrue(isotope_quality(data,ref,8,10,20)[-1])
        data["spacing"]=1.0005
        self.assertFalse(isotope_quality(data,ref,8,10,20)[-1])
        data["spacing"]=CARBON_13_SHIFT
        data["isolated"][:5]=False
        self.assertFalse(isotope_quality(data,ref,8,10,20)[-1])
        data["isolated"]=True
        self.assertFalse(isotope_quality(data,ref,7,10,20)[-1])
        data["snr"]=14
        self.assertFalse(isotope_quality(data,ref,8,10,20)[-1])
        masses=760.+np.arange(3)*CARBON_13_SHIFT
        promote,ambiguous=isotope_promotion(masses,np.array([True,True,False]))
        np.testing.assert_equal(promote,[False,False,False])
        np.testing.assert_equal(ambiguous,[False,False,True])

    def test_four_category_tps(self):
        matrix=[ion for ion in matrix_library("DAN",polarity="negative") if ion.use_for_calibration][:4]
        endogenous=np.linspace(550,950,18)
        prepared=[fixture(f"section_{i}",matrix,endogenous) for i in range(3)]
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            out=work/"run"
            whitelist=work/"matrix.csv"
            with whitelist.open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("ion_name","theoretical_mz","polarity","use_for_calibration","formula"))
                writer.writerows((i.ion_name,i.theoretical_mz,i.polarity,i.use_for_calibration,i.formula)
                                 for i in matrix)
                writer.writerow(("excluded M+2",matrix[0].theoretical_mz+2*CARBON_13_SHIFT,
                                 "negative",True,""))
            args=["--input",str(work/"unused.parquet"),"--output-dir",str(out),"--matrix-whitelist",
                  str(whitelist),"--polarity","negative","--resolving-power","20000"]
            with patch("msi_workflow.preprocessing.adaptive.run_pipeline.inputs",return_value=prepared):
                for phase in ("prepare","topology","calibrate"):
                    main(args+["--phase",phase])
            summary=json.loads((out/"calibration_summary.json").read_text())
            self.assertEqual(set(summary["anchor_sources"]),{"matrix_M0","matrix_M1","endogenous_M0","endogenous_M1"})
            for audit in summary["anchor_sources"].values():
                self.assertGreater(audit["references"],0)
                self.assertLess(audit["post_median_abs_ppm"],1.,summary["anchor_sources"])
            self.assertGreater(summary["matrix_m1_saturation_recovery_pct"],0.)
            table=read_table(out/"hybrid_calibration_anchors.tsv")
            self.assertFalse(any("M+2" in row["name"] for row in table))
            names={row["name"]:row for row in table}
            for row in table:
                self.assertEqual(row["mass_held_out"],names[row["parent_anchor"]]["mass_held_out"])
            self.assertTrue((out/"01_anchor_coverage_saturation.png").is_file())

    @unittest.skipUnless(importlib.util.find_spec("anndata"),"anndata is required for H5AD export")
    def test_export_has_no_matrix_features(self):
        import anndata

        ion=matrix_library("DAN",polarity="negative")[0]
        section=fixture("one",[ion],[])
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            np.save(out/"matrix_stripping_masses.npy",stripping_masses([ion]))
            masses=np.array([ion.theoretical_mz,ion.theoretical_m1_mz,600.])
            modes=SimpleNamespace(bins=np.array([0,1,2]))
            setup=SimpleNamespace(mz=lambda bins:masses[bins])
            assay={"indices":np.arange(3),"sections":[csr_matrix(np.ones((len(section.x),3)))]}
            stats={i:(1.,1.,5.,1.,1.,30.,True,True,True) for i in range(3)}
            kept=export_h5ad([section],out,modes,setup,assay,{(0,0):(np.arange(3),stats)},0,15.,0.)
            self.assertEqual(kept,1)
            saved=anndata.read_h5ad(out/"aligned_feature_matrix.h5ad")
            self.assertFalse(matrix_overlap(saved.var["mz"],stripping_masses([ion]),10).any())
