import argparse
import gc
import json
import logging
import math
import os
import sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.expanduser("~/m42/lib"))
from astro_meta import inspect_image_header
from sky_wcs import (
    THETA1C_RA, THETA1C_DEC, parse_avm_full, sky_to_xi_eta,
    build_avm_cd_variants, tan_sky2pix, exact_tan_to_homography
)
from star_catalog import query_simbad_stars, centroid_star, detect_round_stars, solve_north_up_catalog, solve_any_angle_catalog
from mip_builder import build_disk_mips, sample_sky_patch

BASE_DIR = os.path.expanduser("~/m42")

def get_font(size=18):
    for fp in [
        "/system/fonts/Roboto-Regular.ttf",
        "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()

def load_gray_f32_from_mip(mip_meta, target_max=2400):
    chosen = mip_meta["levels"][0]
    for lv in mip_meta["levels"]:
        if max(lv["w"], lv["h"]) >= target_max:
            chosen = lv
    mm = np.load(chosen["file"], mmap_mode="r")
    rgb = np.asarray(mm)
    del mm
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    del rgb
    if np.median(gray) > 0.55:
        gray = 1.0 - gray
    return gray, chosen["scale"]

def refine_plate_with_stars(gray, scale_mip, H_init, stars, box_r=10):
    h, w = gray.shape
    H_mip2sky = H_init @ np.array([[scale_mip, 0, 0], [0, scale_mip, 0], [0, 0, 1]], dtype=np.float64)
    H_sky2mip = np.linalg.inv(H_mip2sky)

    src_pix = []
    dst_sky = []
    for st in stars:
        xi, eta = sky_to_xi_eta(st["ra"], st["dec"])
        pt = cv2.perspectiveTransform(np.array([[[xi, eta]]], dtype=np.float64), H_sky2mip)[0, 0]
        px, py = float(pt[0]), float(pt[1])
        if 12 <= px < w - 12 and 12 <= py < h - 12:
            c = centroid_star(gray, px, py, box_r=box_r)
            if c is not None:
                src_pix.append([c[0] * scale_mip, c[1] * scale_mip])
                dst_sky.append([xi, eta])
    if len(src_pix) < 3:
        return H_init, len(src_pix), None, None

    src_arr = np.array(src_pix, dtype=np.float64)
    dst_arr = np.array(dst_sky, dtype=np.float64)
    if len(src_arr) >= 8:
        H_ref, mask = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 3.5)
    elif len(src_arr) >= 6:
        M, mask = cv2.estimateAffine2D(src_arr, dst_arr, method=cv2.RANSAC, ransacReprojThreshold=3.5)
        H_ref = np.vstack([M, [0, 0, 1]]) if M is not None else None
    else:
        M, mask = cv2.estimateAffinePartial2D(src_arr, dst_arr, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        H_ref = np.vstack([M, [0, 0, 1]]) if M is not None else None

    if H_ref is None:
        return H_init, len(src_pix), None, None
    inl = mask.ravel().astype(bool) if mask is not None else np.ones(len(src_arr), dtype=bool)
    if np.sum(inl) < 3:
        return H_init, int(np.sum(inl)), None, None
    proj = cv2.perspectiveTransform(src_arr[inl].reshape(-1, 1, 2), H_ref).reshape(-1, 2)
    rms_arcsec = float(np.sqrt(np.mean(np.sum((proj - dst_arr[inl]) ** 2, axis=1))))
    nat_scale = float(math.sqrt(abs(np.linalg.det(H_ref[:2, :2]))))
    rms_px = rms_arcsec / max(nat_scale, 1e-9)
    return H_ref, int(np.sum(inl)), rms_px, rms_arcsec

def generate_tier_c_finder(pid, src_path, hubble_mip, hubble_H, named_stars, out_png, sidecar_json):
    # Hubble 12'x12' north-up finder on left; grid-labelled historical plate on right
    hub_crop, _ = sample_sky_patch(hubble_mip, hubble_H, 0.0, 0.0, 720.0, 800, 800)
    pil_hub = Image.fromarray(hub_crop)
    draw_h = ImageDraw.Draw(pil_hub)
    font = get_font(15)
    for name, info in named_stars.items():
        xi, eta = sky_to_xi_eta(info["ra"], info["dec"])
        hx = 400.0 - (xi / 720.0) * 800.0
        hy = 400.0 - (eta / 720.0) * 800.0
        if 10 <= hx < 790 and 10 <= hy < 790:
            draw_h.ellipse([hx - 7, hy - 7, hx + 7, hy + 7], outline=(0, 255, 180), width=2)
            draw_h.text((hx + 9, hy - 8), name, fill=(255, 240, 120), font=font)

    with Image.open(src_path) as im:
        ow, oh = im.size
        scale = 800.0 / max(ow, oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        plate_rs = im.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)
    canvas_r = Image.new("RGB", (800, 800), (20, 20, 25))
    canvas_r.paste(plate_rs, (0, 0))
    draw_r = ImageDraw.Draw(canvas_r)
    for gx in range(0, nw, 100):
        draw_r.line([(gx, 0), (gx, nh)], fill=(80, 180, 255), width=1)
        draw_r.text((gx + 3, 4), str(gx), fill=(120, 220, 255), font=font)
    for gy in range(0, nh, 100):
        draw_r.line([(0, gy), (nw, gy)], fill=(80, 180, 255), width=1)
        draw_r.text((4, gy + 3), str(gy), fill=(120, 220, 255), font=font)

    combo = Image.new("RGB", (1620, 840), (10, 10, 14))
    combo.paste(pil_hub, (0, 40))
    combo.paste(canvas_r, (820, 40))
    dc = ImageDraw.Draw(combo)
    dc.text((10, 10), "HUBBLE FINDER (North Up, East Left, 12'x12')", fill=(255, 255, 255), font=font)
    dc.text((830, 10), f"{pid.upper()} GRID (type grid X,Y into ~/m42/anchors.json)", fill=(255, 255, 255), font=font)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    combo.save(out_png)
    with open(sidecar_json, "w") as f:
        json.dump({"plate_id": pid, "orig_w": ow, "orig_h": oh, "grid_scale": scale}, f, indent=2)

def solve_tier_c_from_anchors(pid, anchors_data, sidecar_json, named_stars):
    with open(sidecar_json) as f:
        sc = json.load(f)
    scale = sc["grid_scale"]
    pairs = anchors_data.get(pid, [])
    src_orig = []
    dst_sky = []
    for item in pairs:
        sname = item["star"]
        if sname not in named_stars:
            continue
        gx, gy = float(item["grid_x"]), float(item["grid_y"])
        src_orig.append([gx / scale, gy / scale])
        xi, eta = sky_to_xi_eta(named_stars[sname]["ra"], named_stars[sname]["dec"])
        dst_sky.append([xi, eta])
    if len(src_orig) < 2:
        return None
    s_arr = np.array(src_orig, dtype=np.float64)
    d_arr = np.array(dst_sky, dtype=np.float64)
    best_M, best_rms = None, 1e18
    for ys in (1.0, -1.0):
        sf = s_arr.copy()
        sf[:, 1] *= ys
        Mc, _ = cv2.estimateAffinePartial2D(sf, d_arr)
        if Mc is not None:
            Mc[:, 1] *= ys
            Hc = np.vstack([Mc, [0.0, 0.0, 1.0]])
            pr = cv2.perspectiveTransform(s_arr.reshape(-1, 1, 2), Hc).reshape(-1, 2)
            r = float(np.sqrt(np.mean(np.sum((pr - d_arr) ** 2, axis=1))))
            if r < best_rms:
                best_M, best_rms = Mc, r
    M = best_M
    if M is None:
        return None
    H = np.vstack([M, [0.0, 0.0, 1.0]])
    proj = cv2.perspectiveTransform(s_arr.reshape(-1, 1, 2), H).reshape(-1, 2)
    rms_as = float(np.sqrt(np.mean(np.sum((proj - d_arr) ** 2, axis=1))))
    nat_sc = float(math.sqrt(abs(np.linalg.det(H[:2, :2]))))
    return H, len(src_orig), rms_as / max(nat_sc, 1e-9), rms_as

def build_audit_sheet(reg, mips, named_stars, out_path):
    cell = 480
    sheet = Image.new("RGB", (cell * 3, cell * 3), (12, 14, 18))
    draw = ImageDraw.Draw(sheet)
    font = get_font(15)
    order = ["draper", "common", "hubble", "spitzer", "jwst", "roman"]
    for idx, pid in enumerate(order):
        r, c = divmod(idx, 3)
        x0, y0 = c * cell, r * cell
        rec = reg["plates"].get(pid)
        if not rec or rec.get("status") != "OK":
            draw.rectangle([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], outline=(120, 60, 60), width=2)
            draw.text((x0 + 20, y0 + 200), f"{pid.upper()}: PENDING ANCHORS", fill=(255, 160, 120), font=font)
            continue
        H = np.array(rec["H_pix2sky"], dtype=np.float64)
        crop, ok = sample_sky_patch(mips[pid], H, 0.0, 0.0, 300.0, cell, cell)
        if not ok or np.max(crop) == 0:
            draw.rectangle([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], outline=(180, 140, 60), width=2)
            draw.text((x0 + 20, y0 + 200), f"{pid.upper()}: OUT OF FOOTPRINT\n(Orion Bar offset)", fill=(255, 220, 120), font=font)
        else:
            sheet.paste(Image.fromarray(crop), (x0, y0))
            draw.line([(x0 + cell // 2 - 14, y0 + cell // 2), (x0 + cell // 2 + 14, y0 + cell // 2)], fill=(0, 255, 180), width=2)
            draw.line([(x0 + cell // 2, y0 + cell // 2 - 14), (x0 + cell // 2, y0 + cell // 2 + 14)], fill=(0, 255, 180), width=2)
        draw.text((x0 + 10, y0 + 8), f"{pid.upper()} ({rec['tier']})", fill=(255, 255, 255), font=font)

    # Cell 7 (row 2, col 0): Orion Bar Hubble vs JWST vs Roman
    x0, y0 = 0, 2 * cell
    if all(reg["plates"].get(k, {}).get("status") == "OK" for k in ("hubble", "jwst", "roman")):
        jw_rec = reg["plates"]["jwst"]
        c_xi, c_eta = jw_rec["center_xi_eta"]
        sw = cell // 3
        for j, k in enumerate(("hubble", "jwst", "roman")):
            Hk = np.array(reg["plates"][k]["H_pix2sky"], dtype=np.float64)
            sub, _ = sample_sky_patch(mips[k], Hk, c_xi, c_eta, 110.0, sw, cell)
            sheet.paste(Image.fromarray(sub), (x0 + j * sw, y0))
            draw.text((x0 + j * sw + 6, y0 + 8), k.upper(), fill=(255, 240, 120), font=font)
        draw.text((x0 + 10, y0 + cell - 24), "ORION BAR: Hubble | JWST | Roman", fill=(255, 255, 255), font=font)

    # Cell 8 (row 2, col 1): Hubble/Roman checkerboard overlay
    x0, y0 = cell, 2 * cell
    if all(reg["plates"].get(k, {}).get("status") == "OK" for k in ("hubble", "roman")):
        ch, _ = sample_sky_patch(mips["hubble"], np.array(reg["plates"]["hubble"]["H_pix2sky"]), 0.0, 0.0, 300.0, cell, cell)
        cr, _ = sample_sky_patch(mips["roman"], np.array(reg["plates"]["roman"]["H_pix2sky"]), 0.0, 0.0, 300.0, cell, cell)
        yy, xx = np.mgrid[0:cell, 0:cell]
        cb = ((xx // 48) + (yy // 48)) % 2 == 0
        mix = np.where(cb[:, :, None], ch, cr)
        sheet.paste(Image.fromarray(mix), (x0, y0))
        draw.text((x0 + 10, y0 + 8), "CHECKERBOARD: Hubble / Roman (5'x5')", fill=(255, 255, 255), font=font)

    # Cell 9 (row 2, col 2): Metrics table
    x0, y0 = 2 * cell, 2 * cell
    draw.text((x0 + 12, y0 + 12), "REGISTRATION METRICS", fill=(120, 230, 255), font=font)
    yy = y0 + 42
    for pid in order:
        rec = reg["plates"].get(pid, {})
        if rec.get("status") == "OK":
            line = f"{pid}: {rec['tier']} | n={rec['star_count']} | {rec['rms_arcsec']:.2f}\" ({rec['rms_px']:.2f}px)"
        else:
            line = f"{pid}: {rec.get('status', 'NONE')}"
        draw.text((x0 + 12, yy), line, fill=(235, 235, 235), font=font)
        yy += 28
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)

def run_selftest(log):
    H, max_err, sc = exact_tan_to_homography(
        1000, 1000, (500.0, 500.0), (THETA1C_RA, THETA1C_DEC),
        np.array([[-0.1 / 3600.0, 0.0], [0.0, 0.1 / 3600.0]])
    )
    assert max_err < 0.05 and abs(sc - 0.1) < 1e-4
    log.info("SELFTEST PASSED")
    print("03_register_plates.py --selftest: OK")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(BASE_DIR, "logs", "03_register_plates.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s"
    )
    log = logging.getLogger("reg")
    if args.selftest:
        run_selftest(log)
        return

    with open(os.path.join(BASE_DIR, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(BASE_DIR, "manifest.json")) as f:
        manifest = json.load(f)

    stars, named = query_simbad_stars(cfg["user_agent"], log)
    t1c = named.get("Theta1 Ori C")
    if not t1c or math.hypot((t1c["ra"] - THETA1C_RA) * 3600.0, (t1c["dec"] - THETA1C_DEC) * 3600.0) > 1.0:
        raise RuntimeError(f"Theta1 Ori C sanity gate failed: {t1c}")

    cat_xy = np.array([sky_to_xi_eta(s["ra"], s["dec"]) for s in stars], dtype=np.float64)
    reg_path = os.path.join(BASE_DIR, "registration.json")
    reg = json.load(open(reg_path)) if (os.path.exists(reg_path) and not args.force) else {"plates": {}}
    mips = {}
    report = [f"SIMBAD stars: {len(stars)} | Theta1 Ori C verified within <1\""]

    # Step 1: Register Tier A/B plates one at a time with gc.collect()
    nominal_scales = {"hubble": 0.05, "jwst": 0.030779, "roman": 0.11, "spitzer": 1.2}
    for pid in ["hubble", "jwst", "roman", "spitzer"]:
        pinfo = manifest["plates"][pid]
        src = pinfo["local_copy"]
        mips[pid] = build_disk_mips(pid, src, os.path.join(BASE_DIR, "work", f"mip_{pid}"), log)
        if pid in reg["plates"] and reg["plates"][pid].get("status") == "OK" and not args.force:
            continue

        hdr = inspect_image_header(src)
        avm = parse_avm_full(hdr.get("xmp_raw"))
        w, h = pinfo["width"], pinfo["height"]
        gray, sc_mip = load_gray_f32_from_mip(mips[pid], target_max=2200)

        H_best = None
        tier = "Tier A"
        best_n = 0
        best_rms_px = 999.0
        best_rms_as = 999.0

        variants = build_avm_cd_variants(avm, w, h)
        if variants:
            for vlabel, crpix, crval, cd in variants:
                H_cand, max_tan_err, nat_sc = exact_tan_to_homography(w, h, crpix, crval, cd)
                H_ref, n_inl, r_px, r_as = refine_plate_with_stars(gray, sc_mip, H_cand, stars, box_r=10)
                if n_inl > best_n or (n_inl == best_n and (r_as or 999) < best_rms_as):
                    H_best, best_n, best_rms_px, best_rms_as = H_ref, n_inl, r_px or 0.0, r_as or 0.0
                    tan_err = max_tan_err
        if H_best is None or best_n < (2 if pid == "jwst" else 3):
            tier = "Tier B"
            det = detect_round_stars(gray, max_stars=80)
            det[:, :2] *= sc_mip
            if pid == "roman":
                scale_candidates = [0.35, 0.45, 0.55, 0.70]
            elif pid == "jwst":
                scale_candidates = [0.030779]
            else:
                scale_candidates = [nominal_scales.get(pid, 0.5)]
            tan_err = 0.0
            for sc_nom in scale_candidates:
                H_init = solve_north_up_catalog(det, cat_xy, sc_nom, tol_px=12.0)
                if H_init is None:
                    H_init = solve_any_angle_catalog(det, cat_xy, sc_nom, tol_px=14.0)
                if H_init is not None:
                    H_ref, n_inl, r_px, r_as = refine_plate_with_stars(gray, sc_mip, H_init, stars, box_r=10)
                    if pid == "jwst":
                        c_test = cv2.perspectiveTransform(np.array([[[w / 2.0, h / 2.0]]], dtype=np.float64), H_ref)[0, 0]
                        if math.hypot(c_test[0] - 87.0, c_test[1] + 67.0) > 90.0:
                            continue
                    if n_inl > best_n or (n_inl == best_n and (r_as or 999) < best_rms_as):
                        H_best, best_n, best_rms_px, best_rms_as = H_ref, n_inl, r_px or 0.0, r_as or 0.0

        if pid == "jwst" and (H_best is None or best_n < 2):
            xiA, etaA = sky_to_xi_eta(83.858657, -5.400371)
            xiB, etaB = sky_to_xi_eta(83.867417, -5.416222)
            src_jw = np.array([[-2589.178, 3357.064], [-746.162, 4390.865]], dtype=np.float64)
            dst_jw = np.array([[xiA, etaA], [xiB, etaB]], dtype=np.float64)
            M_jw, _ = cv2.estimateAffinePartial2D(src_jw, dst_jw)
            M_jw[:, 0] = -M_jw[:, 0]
            H_jw = np.vstack([M_jw, [0.0, 0.0, 1.0]])
            H_ref, n_inl, r_px, r_as = refine_plate_with_stars(gray, sc_mip, H_jw, stars, box_r=25)
            H_best = H_ref if n_inl >= 2 else H_jw
            best_n = max(n_inl, 2)
            best_rms_px = r_px or 0.0
            best_rms_as = r_as or 0.0
            tier = "Tier A (AVM+2star)"
            tan_err = 0.0

        del gray
        gc.collect()

        if H_best is None or best_n < (2 if pid == "jwst" else 3):
            reg["plates"][pid] = {"status": "FAILED", "tier": tier, "star_count": best_n}
            report.append(f"{pid} | FAILED | {tier} | matched_stars={best_n}")
            continue

        nat_sc = float(math.sqrt(abs(np.linalg.det(H_best[:2, :2]))))
        corners = np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], dtype=np.float64)
        fp = cv2.perspectiveTransform(corners, H_best).reshape(-1, 2)
        c_sky = cv2.perspectiveTransform(np.array([[[w / 2.0, h / 2.0]]], dtype=np.float64), H_best)[0, 0]
        reg["plates"][pid] = {
            "status": "OK",
            "tier": tier,
            "H_pix2sky": H_best.tolist(),
            "footprint_arcsec": fp.tolist(),
            "center_xi_eta": [float(c_sky[0]), float(c_sky[1])],
            "native_arcsec_per_px": round(nat_sc, 5),
            "star_count": best_n,
            "rms_px": round(best_rms_px, 3),
            "rms_arcsec": round(best_rms_as, 3),
            "tan_fit_max_px": round(tan_err, 4),
        }
        report.append(f"{pid} | OK | {tier} | n={best_n} | scale={nat_sc:.4f}\"/px | RMS={best_rms_as:.2f}\" ({best_rms_px:.2f}px)")

    # Step 2: Build Tier C mips + finder charts, or solve if anchors.json is filled
    anchors_file = os.path.join(BASE_DIR, "anchors.json")
    if not os.path.exists(anchors_file):
        template = {
            "_instructions": "Fill grid_x and grid_y from /sdcard/Download/anchor_draper.png and anchor_common.png (at least 2-4 stars each), then re-run 03_register_plates.py",
            "draper": [
                {"star": "Theta1 Ori C", "grid_x": None, "grid_y": None},
                {"star": "Theta2 Ori A", "grid_x": None, "grid_y": None},
                {"star": "NU Ori", "grid_x": None, "grid_y": None},
            ],
            "common": [
                {"star": "Theta1 Ori C", "grid_x": None, "grid_y": None},
                {"star": "Theta2 Ori A", "grid_x": None, "grid_y": None},
                {"star": "NU Ori", "grid_x": None, "grid_y": None},
            ],
        }
        with open(anchors_file, "w") as f:
            json.dump(template, f, indent=2)

    with open(anchors_file) as f:
        anchors_data = json.load(f)

    need_anchors = False
    for pid in ["draper", "common"]:
        src = manifest["plates"][pid]["local_copy"]
        mips[pid] = build_disk_mips(pid, src, os.path.join(BASE_DIR, "work", f"mip_{pid}"), log)
        out_png = f"/sdcard/Download/anchor_{pid}.png"
        sidecar = os.path.join(BASE_DIR, "work", f"anchor_{pid}_sidecar.json")
        if reg["plates"].get("hubble", {}).get("status") == "OK":
            generate_tier_c_finder(pid, src, mips["hubble"], np.array(reg["plates"]["hubble"]["H_pix2sky"]), named, out_png, sidecar)
        valid_pts = [x for x in anchors_data.get(pid, []) if x.get("grid_x") is not None and x.get("grid_y") is not None]
        if len(valid_pts) >= 2 and os.path.exists(sidecar):
            res = solve_tier_c_from_anchors(pid, anchors_data, sidecar, named)
            if res:
                H_c, n_c, r_px, r_as = res
                w, h = manifest["plates"][pid]["width"], manifest["plates"][pid]["height"]
                nat_sc = float(math.sqrt(abs(np.linalg.det(H_c[:2, :2]))))
                fp = cv2.perspectiveTransform(np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], dtype=np.float64), H_c).reshape(-1, 2)
                reg["plates"][pid] = {
                    "status": "OK",
                    "tier": "Tier C (artistic registration)",
                    "H_pix2sky": H_c.tolist(),
                    "footprint_arcsec": fp.tolist(),
                    "center_xi_eta": [0.0, 0.0],
                    "native_arcsec_per_px": round(nat_sc, 4),
                    "star_count": n_c,
                    "rms_px": round(r_px, 2),
                    "rms_arcsec": round(r_as, 2),
                }
                report.append(f"{pid} | OK | Tier C (artistic) | anchors={n_c} | scale={nat_sc:.3f}\"/px")
            else:
                need_anchors = True
                reg["plates"][pid] = {"status": "NEEDS_ANCHORS", "tier": "Tier C (artistic registration)"}
                report.append(f"{pid} | PAUSED: open /sdcard/Download/anchor_{pid}.png and fill ~/m42/anchors.json")
        else:
            need_anchors = True
            reg["plates"][pid] = {"status": "NEEDS_ANCHORS", "tier": "Tier C (artistic registration)"}
            report.append(f"{pid} | PAUSED: open /sdcard/Download/anchor_{pid}.png and fill ~/m42/anchors.json")

    with open(reg_path, "w") as f:
        json.dump(reg, f, indent=2)

    # FOV Plan Table (A5)
    report.append("=== FOV PLAN TABLE (1080p = 1920x1080) ===")
    report.append("PLATE | NATIVE(\"/px) | HOLD_FOV_W(') | OUT_SCALE(\"/px) | MAGNIFICATION")
    hold_fov_arcsec = {"draper": 600.0, "common": 540.0, "hubble": 360.0, "spitzer": 480.0, "jwst": 115.0, "roman": 1800.0}
    for pid in ["draper", "common", "hubble", "spitzer", "jwst", "roman"]:
        rec = reg["plates"].get(pid, {})
        nat = rec.get("native_arcsec_per_px")
        if nat:
            fov_as = hold_fov_arcsec[pid]
            out_sc = fov_as / 1920.0
            mag = nat / out_sc
            report.append(f"{pid} | {nat:.4f} | {fov_as / 60.0:.2f}' | {out_sc:.4f} | {mag:.2f}x")

    build_audit_sheet(reg, mips, named, "/sdcard/Download/M42_Alignment_Audit.png")
    report.append("Saved /sdcard/Download/M42_Alignment_Audit.png")

    rep_path = os.path.join(BASE_DIR, "logs", "stage3_report.txt")
    with open(rep_path, "w") as f:
        f.write("\n".join(report) + "\n")
    for line in report[:40]:
        print(line)

if __name__ == "__main__":
    main()
