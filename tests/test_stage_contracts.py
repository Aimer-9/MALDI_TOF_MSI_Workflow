"""Exercise revised stage handoffs through their public commands."""

import gzip
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.sparse import csr_matrix, save_npz

from msi_workflow.annotation.mass_match import main as annotate
from msi_workflow.preprocessing.centroids import cached_pixels, main as extract
from msi_workflow.preprocessing.matrix_adapter import main as adapt
from msi_workflow.preprocessing.matrix_search import main as search
from msi_workflow.preprocessing.normalization import main as normalize
from msi_workflow.spatial.multiomics import affine_from_landmarks, footprint, main as integrate
from msi_workflow.statistics.differential import allocations, main as differential
from msi_workflow.statistics.pathways import main as pathways
from msi_workflow.tables import read_table, write_table
from msi_workflow.spatial.photo import polygon_coverage
from msi_workflow.spatial.metabolic_registration import physical_warp
from types import SimpleNamespace
from scipy.spatial import cKDTree


def reference(path):
    path.mkdir()
    with gzip.open(path/"compounds.tsv.gz","wt") as stream:
        stream.write("kegg_id\texact_mass\tname\tpathway_ids\n")
        for i,mass in enumerate((100.,120.,140.)):
            stream.write(f"C{i}\t{mass}\tCompound {i}\t00010\n")
    write_table(path/"pathways.tsv",("map_number","mouse_pathway","category"),[("00010","Test pathway","Test")])


def dat(raw):
    raw.mkdir()
    n,bins=9,64
    spectra=np.tile(np.linspace(1,2,bins,dtype="<f4"),(n,1))
    spectra[:,30]=100
    position=48+4*n
    header=struct.pack("<12I",48,0,0,0,3,3,bins,0,0,0,0,0)
    offsets=np.arange(position,position+n*bins*4,bins*4,dtype="<u4")
    (raw/"fixture.dat").write_bytes(header+offsets.tobytes()+spectra.tobytes())
    (raw/"fixture_info.txt").write_text("Raster: 100,100\nMass Start: 150\nMass End: 165\nDataPoints: 64\nNumber of Spots: 9\n")
    (raw/"fixture_poslog.txt").write_text(" ".join(f"R0X{i%3}Y{i//3}" for i in range(n)))


class StageContracts(unittest.TestCase):
    def test_centroid_cache_and_cache_only_matrix_search(self):
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            dat(work/"raw")
            roi=work/"roi.tsv"
            write_table(roi,("acquisition_id","x","y","roi","is_on_tissue"),
                        (("fixture",i%3*100,i//3*100,"tissue" if i>3 else "off_tissue",i>3) for i in range(9)))
            extract(["--raw",str(work/"raw"),"--out",str(work/"cache"),"--roi",str(roi)])
            pixels=cached_pixels(work/"cache","fixture")
            self.assertEqual(sum(pixels["is_on_tissue"]),5)
            self.assertEqual(pixels["x"][2],200)
            self.assertTrue((work/"cache/extraction_qc.tsv").is_file())

            catalog=work/"test.csv"
            catalog.write_text("matrix_type,polarity,ion_name,theoretical_mz,evidence,source,formula\n"
                               "Fixture,negative,test,157.142857,published_calibrant,test,\n")
            search(["--cache",str(work/"cache"),"--out",str(work/"audit"),"--catalog",str(catalog),
                    "--matrix-type","Fixture","--polarity","negative"])
            self.assertEqual(len(read_table(work/"audit/approved_matrix_anchors.tsv")),1)
            self.assertEqual(len(read_table(work/"audit/matrix_strip_list.tsv")),1)

    def test_sparse_adapter_and_normalization(self):
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            prof,source,out=(work/x for x in ("profile","centroid","out"))
            (prof/"maps").mkdir(parents=True)
            source.mkdir()
            write_table(prof/"manifest.tsv",("acquisition_id","split","raster_x_um","raster_y_um"),
                        [("fixture","training",100,100)])
            (prof/"summary.json").write_text(json.dumps({"roi":"a","selected_normalization":"tic"}))
            write_table(prof/"maps/fixture_pixels.tsv",("x","y","roi","tic","scan_order"),
                        ((i%6,i//6,"a",100+i,i) for i in range(36)))
            write_table(source/"pixels.tsv",("acquisition","x","y"),(("fixture",i%6,i//6) for i in range(36)))
            write_table(source/"features.tsv",("mz",),[(190.,),(120.,)])
            data=np.column_stack((np.arange(36)+2,np.arange(36)+1))
            save_npz(source/"aligned_matrix.npz",csr_matrix(data))
            adapt(["--input",str(source),"--profile-run",str(prof),"--out",str(out)])
            with np.load(out/"matrix/fixture.npz") as a:
                np.testing.assert_equal(a["values"],data[:,::-1])
                self.assertEqual(a["x_um"][1],100)
            normalize(["--run",str(out),"--methods","tic","median","rms","--out",str(work/"norm")])
            self.assertEqual(len(read_table(work/"norm/normalization_qc.tsv")),3)

    def test_annotation_and_pathway_replay(self):
        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            ref=work/"ref"
            reference(ref)
            masses=np.array([100.,120.,140.])-1.007276466621
            write_table(work/"features.tsv",("mz",),((m,) for m in masses))
            write_table(work/"strip.tsv",("theoretical_mz","polarity"),[(masses[0],"negative")])
            annotate(["--features",str(work/"features.tsv"),"--reference",str(ref),
                      "--matrix-strip",str(work/"strip.tsv"),"--scenario","negative_10ppm",
                      "--out",str(work/"matches.tsv")])
            self.assertEqual(len(read_table(work/"matches.tsv")),2)
            run=work/"diff"
            run.mkdir()
            np.savez(run/"pathway_permutations.npz",mz=masses,clean=np.ones(3,bool),reps=np.arange(3),
                     scores=np.array([[2.,2.,2.],[.2,.2,.2]]),realiz=0,priority=np.ones(3,bool),
                     observed=np.ones(3))
            pathways(["--differential",str(run),"--reference",str(ref),"--out",str(work/"pathways")])
            self.assertEqual(len(read_table(work/"pathways/pathway_results.tsv")),1)

    def test_joint_multiomics_h5ad_retains_missing_coverage(self):
        import anndata

        with TemporaryDirectory() as tmp:
            work=Path(tmp)
            run=work/"run"
            (run/"matrix").mkdir(parents=True)
            write_table(run/"manifest.tsv",("acquisition_id","specimen_id","condition","raster_x_um","raster_y_um"),
                        [("fixture","specimen","condition",100,100)])
            (run/"summary.json").write_text(json.dumps({"selected_normalization":"none"}))
            xy=np.array([(x,y) for y in range(4) for x in range(4)])
            vals=np.arange(16,dtype="f4")[:,None]+1
            np.savez(run/"matrix/fixture.npz",x=xy[:,0],y=xy[:,1],values=vals,detected=vals>0,mz=[150.],
                     roi=np.full(16,"a"),tic=np.ones(16),median=np.ones(16))
            spots=anndata.AnnData(X=np.arange(4,dtype="f4")[:,None])
            spots.obsm["spatial"]=np.array([[125,125],[175,175],[225,225],[800,800]])
            spots.write_h5ad(work/"spots.h5ad")
            marks=work/"marks.tsv"
            write_table(marks,("msi_x","msi_y","spot_x_um","spot_y_um","split"),
                        [(0,0,0,0,"train"),(100,0,100,0,"train"),(0,100,0,100,"train"),
                         (100,100,100,100,"holdout")])
            out=work/"out"
            integrate(["--msi-run",str(run),"--st-h5ad",str(work/"spots.h5ad"),"--out",str(out),
                       "--landmarks",str(marks),"--coordinate-units","um","--spot-diameter-um","160"])
            merged=anndata.read_h5ad(out/"joint_multiomics.h5ad")
            self.assertEqual(merged.shape,(4,2))
            self.assertTrue(np.isnan(merged.X[-1,-1]))
            self.assertFalse(merged.obs["msi_coverage_ok"].iloc[-1])
            self.assertTrue(np.isfinite(merged.X[0,-1]))

    def test_differential_writes_replayable_batch_blocked_statistics(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/"run"
            raw=root/"raw"
            masks=root/"masks"
            ref=root/"ref"
            for folder in (run/"matrix",raw,masks):
                folder.mkdir(parents=True)
            reference(ref)
            (run/"summary.json").write_text(json.dumps({"roi":"a"}))
            masses=np.array([100.,120.,140.])-1.007276466621
            write_table(root/"audit.tsv",("mz_center","qc_flag"),((m,"pass") for m in masses))
            manifest=[]
            for i in range(6):
                aid=f"sample{i}"
                manifest.append((aid,f"specimen{i}","A" if i%2==0 else "B",f"batch{i//2}"))
                (raw/f"{aid}_info.txt").write_text(
                    f"Start Time: Fri, 08.11.2024 18:0{i}:00\nLaser Power: {48+i%2}\nMethod: test\n"
                )
                x=np.arange(6)
                data=np.tile(np.array([i+1.,i+2.,i+3.]),(6,1))
                np.savez(run/"matrix"/f"{aid}.npz",mz=masses,x=x,y=np.zeros_like(x),roi=np.full(6,"a"),
                         values=data,detected=data>0,median=np.ones(6),tic=np.ones(6))
                write_table(masks/f"{aid}.tsv",("x","y","roi"),
                            ((j,0,f"domain_{1+j//2}") for j in x))
            write_table(run/"manifest.tsv",("acquisition_id","specimen_id","condition","batch"),manifest)
            out=root/"diff"
            differential(["--run",str(run),"--audit",str(root/"audit.tsv"),"--roi-masks",str(masks),
                          "--raw",str(raw),"--reference",str(ref),"--min-domain-pixels","2",
                          "--scenarios","negative_25ppm","--out",str(out)])
            with np.load(out/"pathway_permutations.npz") as replay:
                self.assertEqual(replay["scores"].shape,(8,3))
                np.testing.assert_equal(replay["allocations"][:,:2].sum(axis=1),1.)
            results=read_table(out/"differential_features.tsv")
            self.assertEqual(len(results),3)
            self.assertTrue(all(r["qc_flag"]=="pass" for r in results))

    def test_spatial_geometry_outputs(self):
        polygon=np.array([[-1,0],[4,0],[4,5],[-1,5]])
        self.assertAlmostEqual(polygon_coverage(polygon,4,5),.8)
        y,x=np.indices((4,4))
        field=np.stack((x,y),axis=-1).astype(float)
        mask=np.ones((4,4),dtype=bool)
        grid=SimpleNamespace(origin=np.array([8,9]),mask=mask,local=field.reshape(-1,2).astype(int))
        ref=SimpleNamespace(origin=np.array([7,9]),mask=mask)
        result=physical_warp(grid,ref,field,mask,100.)
        np.testing.assert_allclose(result["dx"],-100)
        np.testing.assert_allclose(result["jacobian_det"],1.)

    def test_spatial_affine_footprint_and_blocked_permutations(self):
        rows=[dict(msi_x=x,msi_y=y,spot_x_um=2*x+10,spot_y_um=2*y+10,split=split)
              for x,y,split in [(0,0,"train"),(1,0,"train"),(0,1,"train"),(1,1,"holdout")]]
        fit,error=affine_from_landmarks(rows,100)
        self.assertLess(error,1e-6)
        pixels=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
        indices,weights=footprint([.5,.5],cKDTree(pixels),np.eye(2),2.,"square")
        self.assertEqual(len(indices),4)
        self.assertAlmostEqual(weights.sum(),1.)
        matrix,_=allocations(np.array([False,True,False,True]),["a","a","b","b"])
        self.assertEqual(len(matrix),4)
        np.testing.assert_equal(matrix[:,:2].sum(axis=1),1.)

    def test_rms_detrend_and_matrix_control_drift(self):
        from msi_workflow.preprocessing.normalization import normalize
        from msi_workflow.statistics.differential import matrix_control_drift
        rng=np.random.default_rng(7)
        y=np.repeat(np.arange(20,dtype=float),2)
        drift=np.exp(0.03*y)
        vals=rng.uniform(50.,100.,size=(40,4))*drift[:,None]
        tic=vals.sum(axis=1)
        med=np.median(vals,axis=1)
        scaled,valid=normalize(vals,"rms_detrend",tic,med,y=y,sentinel=np.arange(4))
        self.assertTrue(valid.all())
        r_before=abs(np.corrcoef(y,vals[:,0]/np.sqrt((vals**2).mean(axis=1)))[0,1])
        r_after=abs(np.corrcoef(y,scaled[:,0])[0,1])
        self.assertLessEqual(r_after,r_before+0.2)
        mz=np.array([157.077,300.1,400.2])
        mat={"tic":np.array([[100.,10.,20.],[200.,20.,40.],[400.,40.,80.],[400.,40.,80.]])}
        det=np.ones((4,3))
        d_log2,n_ctrl=matrix_control_drift(mz,mat,det,np.array([157.077]))
        self.assertEqual(n_ctrl,1)
        self.assertGreater(d_log2[2],d_log2[0])

    def test_fit_models_fit_all_without_holdout(self):
        from msi_workflow.spatial.domains import Slice, fit_models
        rng=np.random.default_rng(11)
        slices=[]
        coords=[]
        fit_index={}
        for i in range(3):
            n=24
            x=np.repeat(np.arange(6,dtype=float),4)
            y=np.tile(np.arange(4,dtype=float),6)
            sig=rng.normal(size=(n,4))
            sig[x>=3,:2]+=4.0
            slices.append(Slice(f"s{i}","A","train",x,y,np.arange(n),np.ones(n),sig,np.ones((n,4),dtype=bool)))
            coords.append(sig)
            fit_index[i]=np.arange(n)
        models,failures=fit_models(slices,coords,fit_index,domains=(2,),methods=("kmeans",),fit_all=True)
        self.assertFalse(failures)
        self.assertEqual(len(models),1)
        self.assertEqual(models[0].trial.domains,2)


if __name__=="__main__":
    unittest.main()
