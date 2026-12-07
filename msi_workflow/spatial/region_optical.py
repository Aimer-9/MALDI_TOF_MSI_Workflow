"""Project flexImaging raster coordinates onto the acquisition optical image."""
from pathlib import Path
import re
from xml.etree import ElementTree

from matplotlib.path import Path as Polygon
import numpy as np
from PIL import Image


def pair(text):
    result = tuple(float(word) for word in text.split(","))
    if len(result) != 2 or not np.isfinite(result).all():
        raise ValueError(f"Invalid flexImaging coordinate: {text!r}")
    return result


def open_overview(path):
    # A trusted project JPEG can be large. Bound the header size and decode
    # at 1/8 resolution before reading any image pixels.
    saved_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 330_000_000
        with Image.open(path, formats=["JPEG"]) as image:
            width, height = image.size
            if width * height > 650_000_000:
                raise ValueError(f"Optical image exceeds the supported size: {path.name}")
            image.draft("RGB", (max(1,width//8),max(1,height//8)))
            result = np.array(image.convert("RGB"))
    finally:
        Image.MAX_IMAGE_PIXELS = saved_limit
    return result,(result.shape[1]/width,result.shape[0]/height)


def raster_to_image(acquisition, raw):
    aid = acquisition.id
    metadata = ElementTree.parse(raw / f"{aid}.mis")
    image_file = Path(metadata.findtext(".//ImageFile")).name
    ref = np.array(pair(metadata.findtext(".//ReferencePoint")))
    points = [tuple(pair(part) for part in node.text.split(";"))
              for node in metadata.findall(".//TeachPoint")]
    stage, image = (np.array(positions) for positions in zip(*[(p[1],p[0]) for p in points]))
    if len(points) < 3:
        raise ValueError(f"{aid}: at least three teaching points are required")
    stage_center = stage.mean(0)
    to_image, _, rank, _ = np.linalg.lstsq(
        np.c_[stage-stage_center,np.ones(len(stage))], image, rcond=None
    )
    if rank != 3:
        raise ValueError(f"{aid}: teaching points do not define an affine map")
    to_stage = np.linalg.inv(to_image[:2])
    ref_stage = (ref-to_image[2])@to_stage + stage_center
    areas = metadata.findall(".//Area")
    if len(areas) != 1:
        raise ValueError(f"{aid}: expected one flexImaging acquisition area")
    raster_step = np.array(pair(areas[0].findtext("Raster")))
    area = np.array([pair(node.text) for node in areas[0].findall("Point")])
    outline = Polygon(area)
    center_stage = (area.mean(0)-to_image[2])@to_stage + stage_center
    coords = np.c_[acquisition.x,acquisition.y]
    # Poslog coordinates establish the recorded axis directions. The stage
    # origin can differ from the teaching-point origin, so solve translation
    # on the declared reference-point lattice using the acquisition polygon.
    poslog = {}
    for line in (raw / f"{aid}_poslog.txt").read_text().splitlines():
        columns = line.split()
        if len(columns) < 5:
            continue
        code = re.fullmatch(r"R\d+X(\d+)Y(\d+)",columns[2])
        if code is not None:
            poslog[tuple(map(int,code.groups()))] = tuple(map(float,columns[3:5]))
    physical = np.array([poslog[tuple(xy)] for xy in coords])
    slopes = [np.polyfit(coords[:,i],physical[:,i],1)[0] for i in (0,1)]
    signs = np.sign(slopes).astype(int)
    ref_node_est = np.rint(coords.mean(0)-(center_stage-ref_stage)/(raster_step*signs)).astype(int)
    proposals = []
    coarse = coords[::8]
    grid_pixel = np.linalg.norm(np.diag(raster_step)@to_image[:2],axis=1).mean()
    for dx in range(-8,9):
        for dy in range(-8,9):
            node = ref_node_est + (dx,dy)
            pixel = ((coarse-node)*raster_step*signs + ref_stage-stage_center)@to_image[:2]+to_image[2]
            misses = (~outline.contains_points(pixel,radius=.30*grid_pixel)).sum()
            proposals.append((misses,dx*dx+dy*dy,node))
    ranked = []
    for _,distance,node in sorted(proposals,key=lambda item:item[:2])[:24]:
        pixel = ((coords-node)*raster_step*signs + ref_stage-stage_center)@to_image[:2]+to_image[2]
        misses = (~outline.contains_points(pixel,radius=.30*grid_pixel)).sum()
        ranked.append((int(misses),distance,node,pixel))
    outside,_,node,pixel = min(ranked,key=lambda item:item[:2])
    fraction = 1-outside/len(coords)
    if fraction < .95:
        raise ValueError(f"{aid}: only {fraction:.1%} of raster spots map into the .mis acquisition polygon")
    tied = sum(row[0]==outside for row in ranked)
    return image_file,pixel,area,fraction,tied,node,grid_pixel
