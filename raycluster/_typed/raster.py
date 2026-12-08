# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""GDAL adapter: image reading, UTM orthophoto cropping/backdrops, mask polygonization, and heatmap GeoTIFFs."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from osgeo import gdal, ogr, osr  # type: ignore[import-untyped]

from raycluster.types import Float64Array, Int32Array, Points2D, UInt8Image, as_points2d

gdal.UseExceptions()


def _to_uint8(block: Any, nodata: float | None) -> UInt8Image:
    arr = np.asarray(block)
    if arr.dtype == np.uint8:
        return arr.astype(np.uint8, copy=False)
    if arr.dtype == np.uint16:
        return (arr >> 8).astype(np.uint8)
    f = arr.astype(np.float64)
    if nodata is not None:
        f = np.where(f == nodata, 0.0, f)
    hi = float(np.percentile(f, 99.5)) if f.size else 1.0
    lo = float(np.percentile(f, 0.5)) if f.size else 0.0
    scale = 255.0 / max(hi - lo, 1e-9)
    return np.clip((f - lo) * scale, 0, 255).astype(np.uint8)


def raster_size(path: Path) -> tuple[int, int]:
    """Read image ``(width, height)`` using GDAL without decoding full pixels."""
    ds: Any = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise FileNotFoundError(path)
    return int(ds.RasterXSize), int(ds.RasterYSize)


def read_geotransform(path: Path) -> tuple[float, float, float, float, float, float]:
    """Read 6-element GDAL geotransform tuple."""
    ds: Any = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise FileNotFoundError(path)
    gt: Any = ds.GetGeoTransform()
    if gt is None:
        raise ValueError(f"Raster '{path}' lacks geotransform metadata.")
    return (float(gt[0]), float(gt[1]), float(gt[2]), float(gt[3]), float(gt[4]), float(gt[5]))


def read_raster_crs(path: Path) -> tuple[str, int | None]:
    """Read WKT projection and EPSG code from a raster."""
    ds: Any = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        raise FileNotFoundError(path)
    wkt = str(ds.GetProjectionRef() or ds.GetProjection() or "")
    epsg: int | None = None
    if wkt:
        srs: Any = osr.SpatialReference()
        srs.ImportFromWkt(wkt)
        code: Any = srs.GetAuthorityCode(None)
        if code is not None:
            with contextlib.suppress(ValueError, TypeError):
                epsg = int(code)
    return wkt, epsg


def write_image(path: Path, rgb: UInt8Image, jpeg_quality: int | None = None) -> None:
    """Write ``(h, w, 3|4)`` uint8 RGB/RGBA image cleanly via GDAL."""
    h, w, c = rgb.shape
    mem: Any = gdal.GetDriverByName("MEM").Create("", w, h, c, gdal.GDT_Byte)
    for i in range(c):
        mem.GetRasterBand(i + 1).WriteArray(rgb[:, :, i])
    path.parent.mkdir(parents=True, exist_ok=True)
    if jpeg_quality is not None:
        gdal.GetDriverByName("JPEG").CreateCopy(
            str(path), mem, options=[f"QUALITY={int(jpeg_quality)}"]
        )
    else:
        gdal.GetDriverByName("PNG").CreateCopy(str(path), mem, options=["ZLEVEL=6"])
    mem = None
    aux = Path(str(path) + ".aux.xml")
    if aux.exists():
        aux.unlink()


def write_geotiff_rgba(
    path: Path,
    rgba: UInt8Image,
    geotransform: tuple[float, float, float, float, float, float],
    epsg: int,
) -> Path:
    """Write RGBA GeoTIFF to ``path`` (used in tests and spatial products)."""
    h, w = rgba.shape[:2]
    c = rgba.shape[2]
    path.parent.mkdir(parents=True, exist_ok=True)
    ds: Any = gdal.GetDriverByName("GTiff").Create(
        str(path), w, h, c, gdal.GDT_Byte, options=["TILED=YES", "COMPRESS=DEFLATE"]
    )
    ds.SetGeoTransform(geotransform)
    srs: Any = osr.SpatialReference()
    srs.ImportFromEPSG(int(epsg))
    ds.SetProjection(str(srs.ExportToWkt()))
    for i in range(c):
        ds.GetRasterBand(i + 1).WriteArray(rgba[:, :, i])
    ds.FlushCache()
    ds = None
    return path


def load_ortho_backdrop(
    ortho_path: Path | None,
    max_dim: int = 2048,
) -> tuple[UInt8Image, tuple[float, float, float, float]] | None:
    """Load an orthophoto downsampled to ``max_dim`` plus extent ``(xmin, xmax, ymin, ymax)``."""
    if ortho_path is None or not ortho_path.is_file():
        return None
    try:
        ds: Any = gdal.Open(str(ortho_path), gdal.GA_ReadOnly)
        if ds is None:
            return None
        w, h = int(ds.RasterXSize), int(ds.RasterYSize)
        if w <= 0 or h <= 0:
            return None
        scale = min(1.0, float(max_dim) / float(max(w, h)))
        out_w = max(1, round(w * scale))
        out_h = max(1, round(h * scale))
        nb = min(int(ds.RasterCount), 3)
        planes: list[UInt8Image] = []
        for b in range(1, nb + 1):
            band: Any = ds.GetRasterBand(b)
            nodata_raw = band.GetNoDataValue()
            nodata = float(nodata_raw) if nodata_raw is not None else None
            planes.append(
                _to_uint8(band.ReadAsArray(0, 0, w, h, buf_xsize=out_w, buf_ysize=out_h), nodata)
            )
        while len(planes) < 3:
            planes.append(planes[0])
        rgb = np.ascontiguousarray(np.stack(planes, axis=-1))

        x0, dx, _rx, y0, _ry, dy = read_geotransform(ortho_path)
        xmin, xmax = float(x0), float(x0 + float(w) * dx)
        ymin, ymax = float(y0 - float(h) * abs(dy)), float(y0)
        if xmin > xmax:
            xmin, xmax = xmax, xmin
        if ymin > ymax:
            ymin, ymax = ymax, ymin
        return rgb, (xmin, xmax, ymin, ymax)
    except Exception:
        return None


def read_ortho_crop_utm(
    ortho_path: Path | None,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    max_dim: int = 1024,
) -> UInt8Image | None:
    """Read an orthophoto crop matching UTM bounds ``(minx, miny, maxx, maxy)`` with boundless padding."""
    if ortho_path is None or not ortho_path.is_file():
        return None
    try:
        ds: Any = gdal.Open(str(ortho_path), gdal.GA_ReadOnly)
        if ds is None:
            return None
        w, h = int(ds.RasterXSize), int(ds.RasterYSize)
        gt = ds.GetGeoTransform()
        x0, dx, y0, dy = float(gt[0]), float(gt[1]), float(gt[3]), float(gt[5])
        if abs(dx) < 1e-12 or abs(dy) < 1e-12:
            return None

        col_start = int(np.floor((minx - x0) / dx))
        col_end = int(np.ceil((maxx - x0) / dx))
        row_start = int(np.floor((maxy - y0) / dy))
        row_end = int(np.ceil((miny - y0) / dy))

        req_w = max(1, col_end - col_start)
        req_h = max(1, row_end - row_start)
        scale = min(1.0, float(max_dim) / float(max(req_w, req_h)))
        out_w = max(1, round(req_w * scale))
        out_h = max(1, round(req_h * scale))

        out = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        cx0 = max(0, col_start)
        cx1 = min(w, col_end)
        cy0 = max(0, row_start)
        cy1 = min(h, row_end)
        if cx1 <= cx0 or cy1 <= cy0:
            return out

        nb = min(int(ds.RasterCount), 3)
        dst_x0 = round((cx0 - col_start) * out_w / float(req_w))
        dst_x1 = max(dst_x0 + 1, min(out_w, round((cx1 - col_start) * out_w / float(req_w))))
        dst_y0 = round((cy0 - row_start) * out_h / float(req_h))
        dst_y1 = max(dst_y0 + 1, min(out_h, round((cy1 - row_start) * out_h / float(req_h))))
        bw = dst_x1 - dst_x0
        bh = dst_y1 - dst_y0

        planes: list[UInt8Image] = []
        for b in range(1, nb + 1):
            band: Any = ds.GetRasterBand(b)
            nodata_raw = band.GetNoDataValue()
            nodata = float(nodata_raw) if nodata_raw is not None else None
            arr = band.ReadAsArray(cx0, cy0, cx1 - cx0, cy1 - cy0, buf_xsize=bw, buf_ysize=bh)
            planes.append(_to_uint8(arr, nodata))
        while len(planes) < 3:
            planes.append(planes[0])
        out[dst_y0:dst_y1, dst_x0:dst_x1, :] = np.stack(planes, axis=-1)
        return out
    except Exception:
        return None


def polygonize_binary_mask(binary_mask: UInt8Image) -> list[Points2D]:
    """Polygonize non-zero mask pixels into exterior polygon vertex rings using GDAL."""
    if binary_mask.ndim != 2 or binary_mask.size == 0 or not bool(binary_mask.any()):
        return []
    h, w = binary_mask.shape
    mem_drv: Any = gdal.GetDriverByName("MEM")
    ds: Any = mem_drv.Create("", w, h, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    band: Any = ds.GetRasterBand(1)
    band.WriteArray(np.where(binary_mask > 0, np.uint8(1), np.uint8(0)))

    ogr_drv: Any = ogr.GetDriverByName("Memory")
    vec_ds: Any = ogr_drv.CreateDataSource("")
    layer: Any = vec_ds.CreateLayer("poly")
    layer.CreateField(ogr.FieldDefn("val", ogr.OFTInteger))
    gdal.Polygonize(band, band, layer, 0)

    rings: list[Points2D] = []
    for feat in layer:
        geom: Any = feat.GetGeometryRef()
        if geom is None:
            continue
        ring: Any = geom.GetGeometryRef(0)
        if ring is not None and ring.GetPointCount() >= 4:
            pts = np.array(
                [ring.GetPoint(i)[:2] for i in range(ring.GetPointCount() - 1)],
                dtype=np.float64,
            )
            if len(pts) >= 3:
                rings.append(as_points2d(pts))
    return rings


def rasterize_heatmap_and_write_geotiff(
    polygons_utm: Sequence[Points2D],
    bounds_utm: tuple[float, float, float, float],
    pixel_size_m: float,
    out_geotiff: Path,
    epsg: int | None = None,
) -> tuple[Int32Array, tuple[float, float, float, float]]:
    """Rasterize cumulative polygon overlap counts (+1 per detection) into a GeoTIFF."""
    minx, miny, maxx, maxy = bounds_utm
    width = max(1, int(np.ceil((maxx - minx) / max(pixel_size_m, 1e-3))))
    height = max(1, int(np.ceil((maxy - miny) / max(pixel_size_m, 1e-3))))
    actual_maxx = minx + width * pixel_size_m
    actual_miny = maxy - height * pixel_size_m
    gt = (float(minx), float(pixel_size_m), 0.0, float(maxy), 0.0, -float(pixel_size_m))

    heat: Int32Array = np.zeros((height, width), dtype=np.int32)
    mem_drv: Any = gdal.GetDriverByName("MEM")
    ogr_drv: Any = ogr.GetDriverByName("Memory")
    srs_wkt = ""
    if epsg is not None:
        srs: Any = osr.SpatialReference()
        srs.ImportFromEPSG(int(epsg))
        srs_wkt = str(srs.ExportToWkt())

    for poly_pts in polygons_utm:
        if len(poly_pts) < 3:
            continue
        vec_ds: Any = ogr_drv.CreateDataSource("")
        layer: Any = vec_ds.CreateLayer("hit")
        ring_geom: Any = ogr.Geometry(ogr.wkbLinearRing)
        for px, py in poly_pts:
            ring_geom.AddPoint(float(px), float(py))
        ring_geom.AddPoint(float(poly_pts[0, 0]), float(poly_pts[0, 1]))
        poly_geom: Any = ogr.Geometry(ogr.wkbPolygon)
        poly_geom.AddGeometry(ring_geom)
        feat: Any = ogr.Feature(layer.GetLayerDefn())
        feat.SetGeometry(poly_geom)
        layer.CreateFeature(feat)

        tmp_ds: Any = mem_drv.Create("", width, height, 1, gdal.GDT_Byte)
        tmp_ds.SetGeoTransform(gt)
        gdal.RasterizeLayer(tmp_ds, [1], layer, burn_values=[1])
        mask = np.asarray(tmp_ds.GetRasterBand(1).ReadAsArray(), dtype=np.int32)
        heat += mask

    out_geotiff.parent.mkdir(parents=True, exist_ok=True)
    tiff_ds: Any = gdal.GetDriverByName("GTiff").Create(
        str(out_geotiff),
        width,
        height,
        1,
        gdal.GDT_Int32,
        options=["TILED=YES", "COMPRESS=DEFLATE"],
    )
    tiff_ds.SetGeoTransform(gt)
    if srs_wkt:
        tiff_ds.SetProjection(srs_wkt)
    out_band: Any = tiff_ds.GetRasterBand(1)
    out_band.SetNoDataValue(0)
    out_band.WriteArray(heat)
    tiff_ds.FlushCache()
    tiff_ds = None
    return heat, (float(minx), float(actual_miny), float(actual_maxx), float(maxy))


def dummy_f64() -> Float64Array:
    """Keep numpy float64 alias imported."""
    return np.zeros(0, dtype=np.float64)
