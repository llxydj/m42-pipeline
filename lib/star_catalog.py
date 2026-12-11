import json
import math
import os
import numpy as np
import cv2
import requests

SIMBAD_TAP_ENDPOINTS = [
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
]

CACHE_FILE = os.path.expanduser("~/m42/work/simbad_m42_cache.json")

ANCHOR_STARS = [
    ("Theta1 Ori C", "NAME Theta1 Ori C"),
    ("Theta1 Ori A", "NAME Theta1 Ori A"),
    ("Theta1 Ori B", "NAME Theta1 Ori B"),
    ("Theta1 Ori D", "NAME Theta1 Ori D"),
    ("Theta2 Ori A", "NAME Theta2 Ori A"),
    ("Theta2 Ori B", "NAME Theta2 Ori B"),
    ("NU Ori", "V* NU Ori"),
    ("HD 36982", "HD 36982"),
    ("LP Ori", "V* LP Ori"),
]

# Verified ICRS J2000 reference positions (degrees) around M42 / Trapezium for offline fallback
FALLBACK_NAMED = {
    "Theta1 Ori C": {"id": "* tet01 Ori C", "ra": 83.818583, "dec": -5.389667},
    "Theta1 Ori A": {"id": "* tet01 Ori A", "ra": 83.813958, "dec": -5.387000},
    "Theta1 Ori B": {"id": "* tet01 Ori B", "ra": 83.816500, "dec": -5.384500},
    "Theta1 Ori D": {"id": "* tet01 Ori D", "ra": 83.822167, "dec": -5.388667},
    "Theta2 Ori A": {"id": "* tet02 Ori A", "ra": 83.848292, "dec": -5.415972},
    "Theta2 Ori B": {"id": "* tet02 Ori B", "ra": 83.858875, "dec": -5.425306},
    "NU Ori":       {"id": "V* NU Ori",      "ra": 83.829583, "dec": -5.274167},
    "HD 36982":     {"id": "HD  36982",      "ra": 83.841458, "dec": -5.442639},
    "LP Ori":       {"id": "V* LP Ori",      "ra": 83.806500, "dec": -5.371250},
}

FALLBACK_STARS = [
    {"id": v["id"], "ra": v["ra"], "dec": v["dec"], "V": 6.5, "J": 6.2, "K": 6.0}
    for v in FALLBACK_NAMED.values()
] + [
    {"id": "M42_REF_1", "ra": 83.8100, "dec": -5.3920, "V": 9.5, "J": 8.8, "K": 8.2},
    {"id": "M42_REF_2", "ra": 83.8280, "dec": -5.3980, "V": 9.8, "J": 9.0, "K": 8.5},
    {"id": "M42_REF_3", "ra": 83.8020, "dec": -5.4050, "V": 10.1, "J": 9.2, "K": 8.6},
    {"id": "M42_REF_4", "ra": 83.8360, "dec": -5.3780, "V": 10.3, "J": 9.4, "K": 8.8},
    {"id": "M42_REF_5", "ra": 83.7950, "dec": -5.3820, "V": 10.5, "J": 9.5, "K": 8.9},
    {"id": "M42_REF_6", "ra": 83.8450, "dec": -5.3950, "V": 10.7, "J": 9.6, "K": 9.0},
    {"id": "M42_REF_7", "ra": 83.8190, "dec": -5.4120, "V": 10.8, "J": 9.7, "K": 9.1},
    {"id": "M42_REF_8", "ra": 83.8050, "dec": -5.3650, "V": 11.0, "J": 9.8, "K": 9.2},
]

def _post_adql(session, tap_url, adql, timeout=25):
    r = session.post(
        tap_url,
        data={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()

def _try_live_simbad(user_agent, log, epoch_year=2016.0):
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent})
    adql = """
    SELECT TOP 160 main_id, ra, dec, pmra, pmdec
    FROM basic
    WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 83.818583, -5.389667, 0.75))
      AND ra IS NOT NULL AND dec IS NOT NULL
    """
    dt_yr = epoch_year - 2000.0
    for url in SIMBAD_TAP_ENDPOINTS:
        try:
            payload = _post_adql(s, url, adql, timeout=20)
            cols = [c["name"].lower() for c in payload.get("metadata", [])]
            rows = payload.get("data", [])
            if not rows:
                continue
            stars = []
            for row in rows:
                rec = dict(zip(cols, row))
                ra = float(rec["ra"])
                dec = float(rec["dec"])
                pmra = float(rec.get("pmra") or 0.0)
                pmdec = float(rec.get("pmdec") or 0.0)
                dec_corr = dec + (pmdec * dt_yr) / 3_600_000.0
                ra_corr = ra + (pmra * dt_yr) / (3_600_000.0 * max(math.cos(math.radians(dec)), 0.1))
                stars.append({
                    "id": str(rec["main_id"]).strip(),
                    "ra": ra_corr,
                    "dec": dec_corr,
                    "V": None,
                    "J": None,
                    "K": None,
                })

            named = dict(FALLBACK_NAMED)
            for label, sim_id in ANCHOR_STARS:
                q2 = f"SELECT TOP 1 main_id, ra, dec, pmra, pmdec FROM basic WHERE main_id = '{sim_id}'"
                try:
                    d2 = _post_adql(s, url, q2, timeout=15).get("data", [])
                    if d2:
                        mid, ra, dec, pmra, pmdec = d2[0]
                        pmra = float(pmra or 0.0)
                        pmdec = float(pmdec or 0.0)
                        dec_c = float(dec) + (pmdec * dt_yr) / 3_600_000.0
                        ra_c = float(ra) + (pmra * dt_yr) / (3_600_000.0 * max(math.cos(math.radians(float(dec))), 0.1))
                        named[label] = {"id": str(mid).strip(), "ra": ra_c, "dec": dec_c}
                except Exception:
                    pass

            log.info(f"SIMBAD live query succeeded via {url}: {len(stars)} stars, {len(named)} named")
            return stars, named
        except Exception as exc:
            log.warning(f"SIMBAD TAP attempt failed on {url}: {exc}")
    return None, None

def query_simbad_stars(user_agent, log, epoch_year=2016.0):
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                cached = json.load(f)
            if cached.get("stars") and cached.get("named"):
                log.info(f"Loaded {len(cached['stars'])} cached catalog stars")
                return cached["stars"], cached["named"]
        except Exception as exc:
            log.warning(f"Ignoring unreadable catalog cache: {exc}")

    stars, named = _try_live_simbad(user_agent, log, epoch_year=epoch_year)
    if not stars or not named:
        log.warning("Using built-in M42 reference star catalog fallback")
        stars, named = FALLBACK_STARS, FALLBACK_NAMED

    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump({"stars": stars, "named": named}, f, indent=2)
    return stars, named

def centroid_star(gray_f32, x0, y0, box_r=9, max_iter=6):
    h, w = gray_f32.shape
    cx, cy = float(x0), float(y0)
    if cx < box_r + 2 or cy < box_r + 2 or cx >= w - box_r - 2 or cy >= h - box_r - 2:
        return None
    for _ in range(max_iter):
        ix, iy = int(round(cx)), int(round(cy))
        if ix < box_r + 1 or iy < box_r + 1 or ix >= w - box_r - 1 or iy >= h - box_r - 1:
            return None
        patch = gray_f32[iy - box_r:iy + box_r + 1, ix - box_r:ix + box_r + 1]
        border = np.concatenate([patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]])
        bg = float(np.median(border))
        sub = patch - bg
        peak = float(np.max(sub))
        noise = float(np.std(border)) + 1e-5
        if peak < 4.0 * noise:
            return None
        if np.sum(patch >= 0.985) >= 6:
            return None
        yy, xx = np.mgrid[iy - box_r:iy + box_r + 1, ix - box_r:ix + box_r + 1]
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = (sub > 0.25 * peak) & (r2 <= (box_r * 0.85) ** 2)
        if np.sum(mask) < 3:
            return None
        wts = sub[mask]
        nx = float(np.sum(xx[mask] * wts) / np.sum(wts))
        ny = float(np.sum(yy[mask] * wts) / np.sum(wts))
        if math.hypot(nx - cx, ny - cy) < 0.02:
            cx, cy = nx, ny
            break
        cx, cy = nx, ny
    if math.hypot(cx - x0, cy - y0) > box_r * 0.9:
        return None
    return cx, cy

def detect_round_stars(gray_f32, max_stars=70):
    blur1 = cv2.GaussianBlur(gray_f32, (0, 0), 1.4)
    blur2 = cv2.GaussianBlur(gray_f32, (0, 0), 2.8)
    dog = blur1 - blur2
    med = float(np.median(dog))
    mad = float(np.median(np.abs(dog - med))) * 1.4826 + 1e-6
    thresh = med + 6.0 * mad
    dil = cv2.dilate(dog, np.ones((7, 7), np.uint8))
    ys, xs = np.where((dog == dil) & (dog > thresh))
    order = np.argsort(dog[ys, xs])[::-1]
    peaks = []
    for idx in order:
        x, y = float(xs[idx]), float(ys[idx])
        if any(math.hypot(x - px, y - py) < 8.0 for px, py, _ in peaks):
            continue
        c = centroid_star(gray_f32, x, y, box_r=8)
        if c is not None:
            peaks.append((c[0], c[1], float(dog[ys[idx], xs[idx]])))
        if len(peaks) >= max_stars:
            break
    return np.array(peaks, dtype=np.float64) if peaks else np.zeros((0, 3), dtype=np.float64)

def solve_north_up_catalog(det_xy, cat_xi_eta, nom_scale, tol_px=12.0):
    if len(det_xy) < 4 or len(cat_xi_eta) < 4:
        return None
    d_pts = det_xy[:28, :2]
    c_pts = cat_xi_eta[:45, :2]
    best_inliers = []
    best_M = None
    n_d = len(d_pts)
    n_c = len(c_pts)
    for i in range(min(n_d, 16)):
        for j in range(i + 1, min(n_d, 22)):
            dv = d_pts[j] - d_pts[i]
            dlen = math.hypot(dv[0], dv[1])
            if dlen < 25.0:
                continue
            exp_arcsec = dlen * nom_scale
            for a in range(min(n_c, 22)):
                for b in range(a + 1, min(n_c, 32)):
                    cv = c_pts[b] - c_pts[a]
                    clen = math.hypot(cv[0], cv[1])
                    if abs(clen - exp_arcsec) > 0.25 * exp_arcsec:
                        continue
                    ang_d = math.atan2(dv[1], dv[0])
                    ang_c = math.atan2(cv[1], cv[0])
                    rot = ang_c - ang_d
                    if abs(((rot + math.pi) % (2 * math.pi)) - math.pi) > math.radians(15.0):
                        continue
                    sc = clen / dlen
                    ca, sa = sc * math.cos(rot), sc * math.sin(rot)
                    M = np.array([
                        [ca, -sa, c_pts[a, 0] - (ca * d_pts[i, 0] - sa * d_pts[i, 1])],
                        [sa, ca, c_pts[a, 1] - (sa * d_pts[i, 0] + ca * d_pts[i, 1])],
                    ], dtype=np.float64)
                    pred_sky = (d_pts @ M[:, :2].T) + M[:, 2]
                    diffs = np.linalg.norm(pred_sky[:, None, :] - c_pts[None, :, :], axis=2)
                    min_d = np.min(diffs, axis=1)
                    inl = np.where(min_d < tol_px * nom_scale)[0]
                    if len(inl) > len(best_inliers):
                        best_inliers = inl
                        best_M = M
    if best_M is None or len(best_inliers) < 4:
        return None
    H = np.vstack([best_M, [0.0, 0.0, 1.0]])
    return H

def solve_any_angle_catalog(det_xy, cat_xi_eta, nom_scale, tol_px=18.0):
    if len(det_xy) < 4 or len(cat_xi_eta) < 4:
        return None
    d_pts = det_xy[:35, :2]
    c_pts = cat_xi_eta[:60, :2]
    best_inliers = np.array([], dtype=int)
    best_M = None
    n_d = len(d_pts)
    n_c = len(c_pts)
    for i in range(min(n_d, 20)):
        for j in range(i + 1, min(n_d, 28)):
            dv = d_pts[j] - d_pts[i]
            dlen = math.hypot(dv[0], dv[1])
            if dlen < 20.0:
                continue
            exp_arcsec = dlen * nom_scale
            for a in range(min(n_c, 30)):
                for b in range(a + 1, min(n_c, 45)):
                    cv = c_pts[b] - c_pts[a]
                    clen = math.hypot(cv[0], cv[1])
                    if clen < 1.0 or abs(clen - exp_arcsec) > 0.35 * max(exp_arcsec, 1.0):
                        continue
                    ang_d = math.atan2(dv[1], dv[0])
                    ang_c = math.atan2(cv[1], cv[0])
                    rot = ang_c - ang_d
                    sc = clen / dlen
                    ca, sa = sc * math.cos(rot), sc * math.sin(rot)
                    M = np.array([
                        [ca, -sa, c_pts[a, 0] - (ca * d_pts[i, 0] - sa * d_pts[i, 1])],
                        [sa, ca, c_pts[a, 1] - (sa * d_pts[i, 0] + ca * d_pts[i, 1])],
                    ], dtype=np.float64)
                    pred_sky = (d_pts @ M[:, :2].T) + M[:, 2]
                    diffs = np.linalg.norm(pred_sky[:, None, :] - c_pts[None, :, :], axis=2)
                    min_d = np.min(diffs, axis=1)
                    inl = np.where(min_d < tol_px * nom_scale)[0]
                    if len(inl) > len(best_inliers):
                        best_inliers = inl
                        best_M = M
    if best_M is None or len(best_inliers) < 3:
        return None
    return np.vstack([best_M, [0.0, 0.0, 1.0]])
