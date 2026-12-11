import math
import re
import numpy as np
import cv2

THETA1C_RA = 83.818583
THETA1C_DEC = -5.389667

def parse_avm_full(xmp_str):
    if not xmp_str:
        return {}
    out = {}
    tags = [
        "Spatial.CoordinateFrame",
        "Spatial.Equinox",
        "Spatial.ReferenceValue",
        "Spatial.ReferenceDimension",
        "Spatial.ReferencePixel",
        "Spatial.Scale",
        "Spatial.Rotation",
        "Spatial.CoordsystemProjection",
        "Spatial.CoordsysProjection",
        "Spatial.Quality",
        "Credit",
        "Title",
        "Headline",
    ]
    for tag in tags:
        m = re.search(rf"<[^>/]*{re.escape(tag)}[^>]*>(.*?)</[^>]*{re.escape(tag)}>", xmp_str, re.S | re.I)
        if m:
            inner = m.group(1)
            items = re.findall(r"<rdf:li[^>]*>(.*?)</rdf:li>", inner, re.S | re.I)
            if items:
                cleaned = [re.sub(r"<[^>]+>", " ", x) for x in items]
                out[tag] = [re.sub(r"\s+", " ", x).strip() for x in cleaned if re.sub(r"\s+", " ", x).strip()]
            else:
                txt = re.sub(r"<[^>]+>", " ", inner)
                out[tag] = re.sub(r"\s+", " ", txt).strip()
            continue
        m_attr = re.search(rf"{re.escape(tag)}=[\"']([^\"']+)[\"']", xmp_str, re.I)
        if m_attr:
            val = m_attr.group(1).strip()
            out[tag] = val.split() if " " in val and tag.startswith("Spatial.") else val
    return out

def sky_to_xi_eta(ra_deg, dec_deg, ra0=THETA1C_RA, dec0=THETA1C_DEC):
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    r0 = math.radians(ra0)
    d0 = math.radians(dec0)
    dra = ra - r0
    cos_c = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(dra)
    xi_rad = (np.cos(dec) * np.sin(dra)) / cos_c
    eta_rad = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(dra)) / cos_c
    return np.rad2deg(xi_rad) * 3600.0, np.rad2deg(eta_rad) * 3600.0

def xi_eta_to_sky(xi_arcsec, eta_arcsec, ra0=THETA1C_RA, dec0=THETA1C_DEC):
    xi = np.deg2rad(np.asarray(xi_arcsec, dtype=np.float64) / 3600.0)
    eta = np.deg2rad(np.asarray(eta_arcsec, dtype=np.float64) / 3600.0)
    r0 = math.radians(ra0)
    d0 = math.radians(dec0)
    denom = math.cos(d0) - eta * math.sin(d0)
    ra = r0 + np.arctan2(xi, denom)
    dec = np.arctan2(math.sin(d0) + eta * math.cos(d0), np.hypot(denom, xi))
    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)

def build_avm_cd_variants(avm, w, h):
    ref_val = avm.get("Spatial.ReferenceValue")
    scale_list = avm.get("Spatial.Scale")
    ref_pix = avm.get("Spatial.ReferencePixel")
    if not (isinstance(ref_val, list) and len(ref_val) >= 2 and isinstance(scale_list, list) and len(scale_list) >= 2):
        return []
    crval = (float(ref_val[0]), float(ref_val[1]))
    sx = abs(float(scale_list[0]))
    sy = abs(float(scale_list[1]))
    if isinstance(ref_pix, list) and len(ref_pix) >= 2:
        crpix = (float(ref_pix[0]) - 1.0, float(ref_pix[1]) - 1.0)
    else:
        crpix = (w / 2.0, h / 2.0)
    rot_deg = float(avm.get("Spatial.Rotation") or 0.0)
    variants = []
    for rot_sign in (1.0, -1.0):
        for x_sign in (-1.0, 1.0):
            for y_sign in (1.0, -1.0):
                ang = math.radians(rot_sign * rot_deg)
                ca, sa = math.cos(ang), math.sin(ang)
                cd = np.array([
                    [x_sign * sx * ca, -y_sign * sy * sa],
                    [x_sign * sx * sa, y_sign * sy * ca],
                ], dtype=np.float64)
                label = f"rot{int(rot_sign)}_x{int(x_sign)}_y{int(y_sign)}"
                variants.append((label, crpix, crval, cd))
    return variants

def tan_pix2sky(x, y, crpix, crval, cd):
    dx = np.asarray(x, dtype=np.float64) - crpix[0]
    dy = np.asarray(y, dtype=np.float64) - crpix[1]
    xi = np.deg2rad(cd[0, 0] * dx + cd[0, 1] * dy)
    eta = np.deg2rad(cd[1, 0] * dx + cd[1, 1] * dy)
    r0 = math.radians(crval[0])
    d0 = math.radians(crval[1])
    denom = math.cos(d0) - eta * math.sin(d0)
    ra = r0 + np.arctan2(xi, denom)
    dec = np.arctan2(math.sin(d0) + eta * math.cos(d0), np.hypot(denom, xi))
    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)

def tan_sky2pix(ra_deg, dec_deg, crpix, crval, cd):
    xi_as, eta_as = sky_to_xi_eta(ra_deg, dec_deg, crval[0], crval[1])
    xi_deg = xi_as / 3600.0
    eta_deg = eta_as / 3600.0
    inv_cd = np.linalg.inv(cd)
    dx = inv_cd[0, 0] * xi_deg + inv_cd[0, 1] * eta_deg
    dy = inv_cd[1, 0] * xi_deg + inv_cd[1, 1] * eta_deg
    return crpix[0] + dx, crpix[1] + dy

def exact_tan_to_homography(w, h, crpix, crval, cd, grid_n=25):
    xs = np.linspace(0, w - 1, grid_n)
    ys = np.linspace(0, h - 1, grid_n)
    gx, gy = np.meshgrid(xs, ys)
    px = gx.ravel()
    py = gy.ravel()
    ras, decs = tan_pix2sky(px, py, crpix, crval, cd)
    xis, etas = sky_to_xi_eta(ras, decs)
    src = np.column_stack([px, py]).astype(np.float64)
    dst = np.column_stack([xis, etas]).astype(np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err_arcsec = np.hypot(proj[:, 0] - dst[:, 0], proj[:, 1] - dst[:, 1])
    scale = 0.5 * (math.hypot(cd[0, 0], cd[1, 0]) + math.hypot(cd[0, 1], cd[1, 1])) * 3600.0
    max_err_px = float(np.max(err_arcsec) / max(scale, 1e-9))
    return H, max_err_px, scale
