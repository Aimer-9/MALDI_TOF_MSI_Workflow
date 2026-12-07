"""Register the two optical scans and pair native MSI coordinates with slide pixels."""
import argparse
import hashlib

from msi_workflow.cli import path_arguments, resolve_paths, photo_registration_file
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from msi_workflow.spatial.region_optical import open_overview, raster_to_image
from ..tables import read_table, write_table


IMAGE_PATCH = 20
SEARCH_PIXELS = 26


def texture(rgb):
    gray=np.asarray(rgb,dtype=np.float32)@np.array([.299,.587,.114],dtype=np.float32)
    edge=gaussian_filter(gray,.85)-gaussian_filter(gray,3.)
    limit=np.quantile(abs(edge),.99)
    if not limit>0:
        raise ValueError("Image has insufficient structure for registration")
    return np.clip(edge,-limit,limit)


def normalized_match(template,search):
    feature=template-template.mean()
    ones=np.ones_like(template)
    window_totals=fftconvolve(search,ones,"valid")
    window_squares=fftconvolve(search**2,ones,"valid")
    variance=np.maximum(window_squares-window_totals**2/template.size,0)
    norm=np.sqrt(np.sum(feature**2)*variance)
    dots=fftconvolve(search,feature[::-1,::-1],"valid")
    return np.divide(dots,norm,out=np.full_like(dots,-1),where=norm>1e-5)


def coarse_offset(source,target,max_shift=95):
    a,b=source[::4,::4],target[::4,::4]
    image=fftconvolve(b,a[::-1,::-1],"full")
    y,x=np.array(a.shape)-1
    margin=max_shift//4
    region=image[y-margin:y+margin+1,x-margin:x+margin+1]
    dy,dx=np.unravel_index(np.argmax(region),region.shape)
    return np.array([dx-margin,dy-margin])*4


def vertex(prev,center,nxt):
    curvature=prev+nxt-2*center
    if curvature>=0:
        return 0.
    return float(np.clip(.5*(prev-nxt)/curvature,-.5,.5))


def local_matches(source,target,shift):
    matched=[]
    h,w=source.shape
    size=IMAGE_PATCH
    radius=SEARCH_PIXELS
    for row,y in enumerate(range(62,h-62,48)):
        for col,x in enumerate(range(62,w-62,50)):
            tx,ty=np.array([x,y])+shift
            if min(tx-radius-size,ty-radius-size)<0 or tx+radius+size>=w or ty+radius+size>=h:
                continue
            patch=source[y-size:y+size+1,x-size:x+size+1]
            if patch.std()<.25*np.std(source):
                continue
            search=target[ty-size-radius:ty+size+radius+1,tx-size-radius:tx+size+radius+1]
            corr=normalized_match(patch,search)
            dy,dx=np.unravel_index(np.argmax(corr),corr.shape)
            quality=float(corr[dy,dx])
            if not (0<dx<corr.shape[1]-1 and 0<dy<corr.shape[0]-1 and quality>=.55):
                continue
            alternatives=corr.copy()
            alternatives[max(0,dy-4):dy+5,max(0,dx-4):dx+5]=-1
            if quality-alternatives.max()<.04:
                continue
            sub_x=vertex(corr[dy,dx-1],quality,corr[dy,dx+1])
            sub_y=vertex(corr[dy-1,dx],quality,corr[dy+1,dx])
            matched.append((x,y,tx+dx-radius+sub_x,ty+dy-radius+sub_y,quality,(row+col)%4==0))
    return matched


def refine_affine(matches):
    if len(matches)<32:
        raise ValueError("Too few matching image patches to transfer atlas coordinates")
    all_rows=np.array(matches)
    src=all_rows[:,:2]
    dst=all_rows[:,2:4]
    train=~all_rows[:,5].astype(bool)
    if train.sum()<24 or (~train).sum()<8:
        raise ValueError("Too few image patches in the fit or holdout split")
    center=src[train].mean(0)
    design=np.c_[src-center,np.ones(len(src))]
    initial=np.linalg.lstsq(design[train],dst[train],rcond=None)[0]
    fit=least_squares(lambda params:(design[train]@params.reshape(3,2)-dst[train]).ravel(),
                      initial.ravel(),loss="soft_l1",f_scale=1.).x.reshape(3,2)
    pred=design@fit
    distance=np.linalg.norm(pred-dst,axis=1)
    if np.percentile(distance[~train],95)>2.5 or np.linalg.det(fit[:2])<=0:
        raise ValueError("Image registration exceeded the held-patch error limit")
    return fit,center,pred,distance


def transfer_points(points,source_scale,source_shape,target_shape,fit,center):
    scale=(np.array(target_shape[::-1])-1)/(np.array(source_shape[::-1])-1)
    rotated=(np.array(target_shape[::-1])-1)-((points+.5)*source_scale-.5)*scale
    return (rotated-center)@fit[:2]+fit[2]


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda:source.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def read_photo(raw, photoreg=None):
    photo, _ = open_overview(raw / "1_0000.jpg")
    src, scale = open_overview(raw / "1_0002.jpg")
    if photoreg is None:
        source = zoom(texture(src), np.array(photo.shape[:2]) / src.shape[:2],
                      order=1, prefilter=False)[::-1, ::-1]
        target = texture(photo)
        matches = local_matches(source, target, coarse_offset(source, target))
        fit, center, _, errors = refine_affine(matches)
        held = np.array(matches)[:,5].astype(bool)
        mapping = {
            "base_photo": "1_0000.jpg", "acquisition_photo": "1_0002.jpg",
            "photo_preview_shape": list(photo.shape[:2]), "initial_rotation_deg": 180,
            "affine_matrix_centered": fit.tolist(), "affine_source_center": center.tolist(),
            "matched_photo_patches": len(matches), "heldout_photo_patches": int(held.sum()),
            "heldout_p95_preview_px": float(np.percentile(errors[held], 95)),
            "heldout_patch_rmse_preview_px":float(np.sqrt(np.mean(errors[held]**2))),
        }
    else:
        mapping = json.loads(photo_registration_file(photoreg).read_text())
    mapping["affine_source"]="estimated" if photoreg is None else "reviewed_json"
    if mapping["photo_preview_shape"] != list(photo.shape[:2]) or mapping["base_photo"] != "1_0000.jpg":
        raise ValueError("Photo registration and current preview do not match")
    if mapping.get("source_preview_shape", list(src.shape[:2])) != list(src.shape[:2]):
        raise ValueError("Photo registration and acquisition preview do not match")
    checksums={name:sha256(raw/name) for name in ("1_0000.jpg","1_0002.jpg")}
    if mapping.get("image_sha256",checksums)!=checksums:
        raise ValueError("Photo registration refers to different image content")
    mapping.update(source_preview_shape=list(src.shape[:2]),source_scale=list(scale),
                   image_sha256=checksums,raw_dir=str(raw.resolve()))
    return photo, mapping


def fixed_photo_coordinates(raw, registration, grids, output):
    photo, meta = read_photo(raw, registration)
    return write_photo_coordinates(raw, photo, meta, grids, output)


def polygon_coverage(polygon,width,height):
    """Compute the polygon area fraction inside the bright-slide rectangle."""
    def area(vertices):
        if len(vertices)<3:
            return 0.
        x,y=np.asarray(vertices).T
        return .5*abs(float(x@np.roll(y,1)-y@np.roll(x,1)))
    total=area(polygon)
    if not total:
        raise ValueError("The acquisition polygon has zero area")
    vertices=np.asarray(polygon)
    for dim,bound,sign in ((0,0.,1),(1,0.,1),(0,width,-1),(1,height,-1)):
        if len(vertices)==0:
            return 0.
        output=[]
        for a,b in zip(np.roll(vertices,1,axis=0),vertices):
            inside_a=sign*(a[dim]-bound)>=0
            inside_b=sign*(b[dim]-bound)>=0
            if inside_a!=inside_b:
                output.append(a+(b-a)*(bound-a[dim])/(b[dim]-a[dim]))
            if inside_b:
                output.append(b)
        vertices=np.array(output)
    return float(np.clip(area(vertices)/total,0,1))


def write_photo_coordinates(raw, photo, meta, grids, output):
    with Image.open(raw / "1_0000.jpg", formats=["JPEG"]) as source:
        scale = np.array(source.size) / np.array(photo.shape[1::-1])
    fit = np.array(meta["affine_matrix_centered"])
    center = np.array(meta["affine_source_center"])
    plotted, checks, msi_y_directions = [], [], []
    with gzip.open(output / "msi_to_bright_pixels.tsv.gz", "wt", newline="") as handle:
        handle.write("acquisition\tmsi_x\tmsi_y\tbright_x_px\tbright_y_px\tpreview_x_px\tpreview_y_px\tacquisition_id\tpixel_idx\tacq_photo_x\tacq_photo_y\tbright_x\tbright_y\tpreview_x\tpreview_y\tin_bright_bounds\tx\ty\n")
        for grid in grids:
            fname,xy,polygon,fraction,*_=raster_to_image(grid.sample,raw)
            if fname != meta["acquisition_photo"]:
                raise ValueError(f"{grid.sample.id}: acquisition photo mismatch")
            p = transfer_points(xy, np.array(meta["source_scale"]), tuple(meta["source_preview_shape"]),
                                photo.shape[:2], fit, center)
            bounds=transfer_points(polygon,np.array(meta["source_scale"]),tuple(meta["source_preview_shape"]),
                                   photo.shape[:2],fit,center)
            polygon_rate=polygon_coverage(bounds,*photo.shape[1::-1])
            if polygon_rate<.95:
                raise ValueError(f"{grid.sample.id}: acquisition polygon extends beyond the bright slide")
            if not np.all((p >= 0) & (p < np.array(photo.shape[1::-1]))):
                raise ValueError(f"{grid.sample.id}: mapped coordinates outside the bright slide")
            original = (p + .5) * scale - .5
            for index,(x,y,(bx,by),(px,py),(ax,ay)) in enumerate(zip(grid.sample.x,grid.sample.y,original,p,xy)):
                aid=grid.sample.id
                pitch=getattr(grid.sample,"pitch",None)
                xu,yu=(x*pitch[0],y*pitch[1]) if pitch is not None else ("","")
                handle.write(f"{aid}\t{x}\t{y}\t{bx:.4f}\t{by:.4f}\t{px:.4f}\t{py:.4f}\t"
                             f"{aid}\t{index}\t{ax:.4f}\t{ay:.4f}\t{bx:.4f}\t{by:.4f}\t{px:.4f}\t{py:.4f}\tTrue\t{xu}\t{yu}\n")
            plotted.append(p)
            native_to_photo = np.linalg.lstsq(np.c_[grid.local, np.ones(len(p))], p, rcond=None)[0]
            vertical_step = float(native_to_photo[1,1])
            if abs(vertical_step) < abs(native_to_photo[1,0]):
                raise ValueError(f"{grid.sample.id}: MSI y axis is not approximately vertical on the slide")
            msi_y_directions.append(vertical_step > 0)
            preview_rmse=meta.get("heldout_patch_rmse_preview_px")
            # Report full-resolution image error only when the fit carries it.
            rmse=float(preview_rmse*np.sqrt(np.mean(scale**2))) if preview_rmse is not None else None
            checks.append(("-".join(grid.sample.id.split("-")[-2:]),len(p),fraction,vertical_step,grid.sample.id,
                           fname,"1_0000.jpg",vertical_step<0,polygon_rate,meta["affine_source"],rmse,"pass"))
    write_table(output/"photo_pairing_qc.tsv",
                ("sample","msi_points","inside_vendor_polygon_fraction","photo_preview_dy_per_msi_y","acquisition_id",
                 "acq_photo_file","bright_slide_file","y_axis_inverted","polygon_in_bounds_rate","affine_source",
                 "heldout_patch_rmse_px","qc_status"),
                checks)
    return photo, plotted, msi_y_directions


def raster_grids(run):
    for row in read_table(run / "manifest.tsv"):
        name = row["acquisition_id"]
        with np.load(run / "matrix" / f"{name}.npz") as matrix:
            x, y = matrix["x"], matrix["y"]
        pitch=(float(row["raster_x_um"]),float(row["raster_y_um"])) if "raster_x_um" in row else None
        yield SimpleNamespace(sample=SimpleNamespace(id=name,x=x,y=y,pitch=pitch),local=np.c_[x,y])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    fields={'run': '--run', 'raw': '--raw', 'out': '--out'}
    path_arguments(parser,fields)
    parser.add_argument("--registration", type=Path, help="Reuse verified photo-registration JSON")
    args = resolve_paths(parser,parser.parse_args(argv),fields)
    photo, mapping = read_photo(args.raw, args.registration)
    args.out.mkdir(parents=True, exist_ok=False)
    _, points, _ = write_photo_coordinates(args.raw, photo, mapping, raster_grids(args.run), args.out)
    mapping.update(total_msi_pixels=sum(map(len, points)), sections=len(points))
    payload=json.dumps(mapping,indent=2)+"\n"
    (args.out/"PHOTO_REGISTRATION.json").write_text(payload)
    (args.out/"summary.json").write_text(payload)
