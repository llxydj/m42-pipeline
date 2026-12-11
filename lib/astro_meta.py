import math
import re
import struct
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ExifTags

Image.MAX_IMAGE_PIXELS = None

MAGIC_SIGS = {
    b"\xff\xd8\xff": "JPEG",
    b"\x89PNG\r\n\x1a\n": "PNG",
    b"II*\x00": "TIFF_LE",
    b"MM\x00*": "TIFF_BE",
    b"SIMPLE  =": "FITS",
}

def check_magic(path):
    with open(path, "rb") as f:
        head = f.read(16)
    for sig, fmt in MAGIC_SIGS.items():
        if head.startswith(sig):
            return fmt
    return "UNKNOWN"

def inspect_image_header(path):
    fmt = check_magic(path)
    info = {
        "format": fmt,
        "width": None,
        "height": None,
        "channels": None,
        "mode": None,
        "bit_depth": 8,
        "exif": {},
        "xmp_raw": None,
    }
    if fmt == "FITS":
        hdr = read_fits_header(path)
        info["width"] = int(hdr.get("NAXIS1", 0))
        info["height"] = int(hdr.get("NAXIS2", 0))
        info["channels"] = int(hdr.get("NAXIS3", 1))
        bp = abs(int(hdr.get("BITPIX", 16)))
        info["bit_depth"] = bp
        info["mode"] = f"FITS_{bp}"
        info["fits_header"] = hdr
        return info

    with Image.open(path) as im:
        info["width"], info["height"] = im.size
        info["mode"] = im.mode
        band_map = {"L": 1, "I;16": 1, "I": 1, "F": 1, "RGB": 3, "RGBA": 4, "CMYK": 4}
        info["channels"] = band_map.get(im.mode, len(im.getbands()))
        if im.mode in ("I;16", "I;16B", "I;16L"):
            info["bit_depth"] = 16
        elif im.mode in ("I", "F"):
            info["bit_depth"] = 32
        raw_exif = im.getexif()
        if raw_exif:
            for k, v in raw_exif.items():
                tag = ExifTags.TAGS.get(k, str(k))
                if isinstance(v, (str, int, float)):
                    info["exif"][tag] = v
        xmp = im.info.get("XML:com.adobe.xmp") or im.info.get("xmp")
        if isinstance(xmp, bytes):
            xmp = xmp.decode("utf-8", errors="replace")
        if not xmp:
            xmp = scan_xmp_packet(path)
        info["xmp_raw"] = xmp
    return info

def scan_xmp_packet(path, max_bytes=2_000_000):
    with open(path, "rb") as f:
        data = f.read(max_bytes)
    start = data.find(b"<x:xmpmeta")
    if start == -1:
        start = data.find(b"<rdf:RDF")
    if start == -1:
        return None
    end = data.find(b"</x:xmpmeta>", start)
    if end != -1:
        end += len(b"</x:xmpmeta>")
    else:
        end = data.find(b"</rdf:RDF>", start)
        if end != -1:
            end += len(b"</rdf:RDF>")
    if end == -1:
        return None
    return data[start:end].decode("utf-8", errors="replace")

def read_fits_header(path):
    cards = {}
    with open(path, "rb") as f:
        while True:
            block = f.read(2880)
            if not block:
                break
            for i in range(0, len(block), 80):
                line = block[i:i+80].decode("ascii", errors="replace")
                key = line[:8].strip()
                if key == "END":
                    return cards
                if len(line) > 10 and line[8:10] == "= ":
                    val_part = line[10:].split("/")[0].strip()
                    if val_part.startswith("'") and val_part.endswith("'"):
                        val = val_part[1:-1].strip()
                    elif val_part in ("T", "F"):
                        val = (val_part == "T")
                    else:
                        try:
                            val = int(val_part)
                        except ValueError:
                            try:
                                val = float(val_part)
                            except ValueError:
                                val = val_part
                    cards[key] = val
    return cards

def parse_avm_xmp(xmp_str):
    if not xmp_str:
        return {}
    avm = {}
    def get_tag(local_name):
        m = re.search(rf"<[^>]*:{local_name}[^>]*>(.*?)</[^>]*:{local_name}>", xmp_str, re.S)
        if m:
            inner = m.group(1)
            items = re.findall(r"<rdf:li[^>]*>(.*?)</rdf:li>", inner, re.S)
            if items:
                return [re.sub(r"\s+", " ", x.strip()) for x in items]
            return re.sub(r"\s+", " ", inner.strip())
        m_attr = re.search(rf':{local_name}="([^"]+)"', xmp_str)
        return m_attr.group(1).strip() if m_attr else None

    for key in [
        "Spatial.CoordinateFrame", "Spatial.Equinox", "Spatial.ReferenceValue",
        "Spatial.ReferenceDimension", "Spatial.ReferencePixel", "Spatial.Scale",
        "Spatial.Rotation", "Spatial.CoordsystemProjection", "Spatial.Quality",
        "Credit", "Publisher", "Title", "Headline", "Description"
    ]:
        short = key.split(".")[-1]
        val = get_tag(short)
        if val is not None:
            avm[key] = val
    return avm

def tan_pix2sky(x, y, crpix, crval, cd_matrix):
    dx = np.asarray(x, dtype=np.float64) - crpix[0]
    dy = np.asarray(y, dtype=np.float64) - crpix[1]
    xi_deg = cd_matrix[0, 0] * dx + cd_matrix[0, 1] * dy
    eta_deg = cd_matrix[1, 0] * dx + cd_matrix[1, 1] * dy
    xi = np.deg2rad(xi_deg)
    eta = np.deg2rad(eta_deg)
    ra0 = math.radians(crval[0])
    dec0 = math.radians(crval[1])
    denom = math.cos(dec0) - eta * math.sin(dec0)
    ra = ra0 + np.arctan2(xi, denom)
    dec = np.arctan2(math.sin(dec0) + eta * math.cos(dec0), np.hypot(denom, xi))
    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)

def derive_wcs_summary(header_info, avm, theta1c_ra=83.818583, theta1c_dec=-5.389667):
    w = header_info.get("width") or 0
    h = header_info.get("height") or 0
    out = {
        "has_wcs": False,
        "source": None,
        "arcsec_per_px": None,
        "fov_arcmin": None,
        "rotation_deg": None,
        "center_ra_deg": None,
        "center_dec_deg": None,
        "footprint_deg": None,
        "contains_theta1_ori_c": None,
    }
    fits_hdr = header_info.get("fits_header")
    if fits_hdr and "CRVAL1" in fits_hdr and "CRVAL2" in fits_hdr:
        crval = (float(fits_hdr["CRVAL1"]), float(fits_hdr["CRVAL2"]))
        crpix = (float(fits_hdr.get("CRPIX1", w / 2.0)) - 1.0, float(fits_hdr.get("CRPIX2", h / 2.0)) - 1.0)
        if "CD1_1" in fits_hdr:
            cd = np.array([
                [float(fits_hdr.get("CD1_1", 0)), float(fits_hdr.get("CD1_2", 0))],
                [float(fits_hdr.get("CD2_1", 0)), float(fits_hdr.get("CD2_2", 0))],
            ], dtype=np.float64)
        else:
            cd1 = float(fits_hdr.get("CDELT1", 0))
            cd2 = float(fits_hdr.get("CDELT2", 0))
            crota = math.radians(float(fits_hdr.get("CROTA2", 0)))
            cd = np.array([
                [cd1 * math.cos(crota), -cd2 * math.sin(crota)],
                [cd1 * math.sin(crota), cd2 * math.cos(crota)],
            ], dtype=np.float64)
        scale_x = math.hypot(cd[0, 0], cd[1, 0]) * 3600.0
        scale_y = math.hypot(cd[0, 1], cd[1, 1]) * 3600.0
        scale = 0.5 * (scale_x + scale_y)
        rot = math.degrees(math.atan2(cd[1, 0], -cd[0, 0]))
        corners_x = np.array([0, w, w, 0], dtype=np.float64)
        corners_y = np.array([0, 0, h, h], dtype=np.float64)
        ras, decs = tan_pix2sky(corners_x, corners_y, crpix, crval, cd)
        cra, cdec = tan_pix2sky(w / 2.0, h / 2.0, crpix, crval, cd)
        out.update({
            "has_wcs": True,
            "source": "FITS_WCS",
            "arcsec_per_px": round(scale, 5),
            "fov_arcmin": [round(w * scale / 60.0, 2), round(h * scale / 60.0, 2)],
            "rotation_deg": round(rot, 2),
            "center_ra_deg": round(float(cra), 6),
            "center_dec_deg": round(float(cdec), 6),
            "footprint_deg": [[round(float(r), 6), round(float(d), 6)] for r, d in zip(ras, decs)],
            "contains_theta1_ori_c": point_in_poly(theta1c_ra, theta1c_dec, ras, decs),
        })
        return out

    ref_val = avm.get("Spatial.ReferenceValue")
    ref_pix = avm.get("Spatial.ReferencePixel")
    scale_list = avm.get("Spatial.Scale")
    if isinstance(ref_val, list) and len(ref_val) >= 2 and isinstance(scale_list, list) and len(scale_list) >= 2:
        try:
            crval = (float(ref_val[0]), float(ref_val[1]))
            sx, sy = float(scale_list[0]), float(scale_list[1])
            if isinstance(ref_pix, list) and len(ref_pix) >= 2:
                crpix = (float(ref_pix[0]) - 1.0, float(ref_pix[1]) - 1.0)
            else:
                crpix = (w / 2.0, h / 2.0)
            rot_deg = float(avm.get("Spatial.Rotation") or 0.0)
            rot_rad = math.radians(rot_deg)
            cd = np.array([
                [sx * math.cos(rot_rad), -sy * math.sin(rot_rad)],
                [sx * math.sin(rot_rad), sy * math.cos(rot_rad)],
            ], dtype=np.float64)
            scale = 0.5 * (abs(sx) + abs(sy)) * 3600.0
            corners_x = np.array([0, w, w, 0], dtype=np.float64)
            corners_y = np.array([0, 0, h, h], dtype=np.float64)
            ras, decs = tan_pix2sky(corners_x, corners_y, crpix, crval, cd)
            cra, cdec = tan_pix2sky(w / 2.0, h / 2.0, crpix, crval, cd)
            out.update({
                "has_wcs": True,
                "source": "AVM_XMP",
                "arcsec_per_px": round(scale, 5),
                "fov_arcmin": [round(w * scale / 60.0, 2), round(h * scale / 60.0, 2)],
                "rotation_deg": round(rot_deg, 2),
                "center_ra_deg": round(float(cra), 6),
                "center_dec_deg": round(float(cdec), 6),
                "footprint_deg": [[round(float(r), 6), round(float(d), 6)] for r, d in zip(ras, decs)],
                "contains_theta1_ori_c": point_in_poly(theta1c_ra, theta1c_dec, ras, decs),
            })
        except (ValueError, TypeError):
            pass
    return out

def point_in_poly(px, py, poly_x, poly_y):
    inside = False
    n = len(poly_x)
    j = n - 1
    for i in range(n):
        xi, yi = poly_x[i], poly_y[i]
        xj, yj = poly_x[j], poly_y[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside