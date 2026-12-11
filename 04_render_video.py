#!/usr/bin/env python3
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.expanduser("~/m42")
sys.path.insert(0, os.path.join(BASE_DIR, "lib"))
from mip_builder import sample_sky_patch as _sample_sky_patch_file

def sample_sky_patch(mip_meta, mip_array, H_pix2sky, center_xi, center_eta, fov_w_arcsec, out_w, out_h):
    """Optimized version using pre-loaded mip array. Returns (warped_rgb, coverage_mask)."""
    H_sky2pix = np.linalg.inv(H_pix2sky)
    half_w = 0.5 * fov_w_arcsec
    half_h = half_w * (out_h / float(out_w))
    M_out2sky = np.array([
        [-fov_w_arcsec / out_w, 0.0, center_xi + half_w],
        [0.0, -fov_w_arcsec / out_w, center_eta + half_h],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    M_out2orig = H_sky2pix @ M_out2sky

    p0 = cv2.perspectiveTransform(np.array([[[out_w / 2.0, out_h / 2.0]]], dtype=np.float64), M_out2orig)[0, 0]
    px = cv2.perspectiveTransform(np.array([[[out_w / 2.0 + 1.0, out_h / 2.0]]], dtype=np.float64), M_out2orig)[0, 0]
    nat_per_out = max(math.hypot(px[0] - p0[0], px[1] - p0[1]), 1e-6)

    arr_h, arr_w = mip_array.shape[:2]
    orig_w, orig_h = mip_meta["levels"][0]["w"], mip_meta["levels"][0]["h"]
    scale = orig_w / arr_w
    S_mip = np.array([[1.0 / scale, 0.0, 0.0], [0.0, 1.0 / scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_out2mip = S_mip @ M_out2orig

    out_corners = np.array([[[0, 0]], [[out_w, 0]], [[out_w, out_h]], [[0, out_h]]], dtype=np.float64)
    mip_corners = cv2.perspectiveTransform(out_corners, M_out2mip).reshape(-1, 2)
    x0 = max(0, int(math.floor(np.min(mip_corners[:, 0]))) - 4)
    y0 = max(0, int(math.floor(np.min(mip_corners[:, 1]))) - 4)
    x1 = min(arr_w, int(math.ceil(np.max(mip_corners[:, 0]))) + 5)
    y1 = min(arr_h, int(math.ceil(np.max(mip_corners[:, 1]))) + 5)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8), np.zeros((out_h, out_w), dtype=np.float32)

    crop = mip_array[y0:y1, x0:x1, :]
    T_crop = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_out2crop = T_crop @ M_out2mip
    M_crop2out = np.linalg.inv(M_out2crop)
    interp = cv2.INTER_LANCZOS4 if nat_per_out < 1.0 else cv2.INTER_AREA
    
    # Warp RGB
    warped = cv2.warpPerspective(crop, M_crop2out, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    
    # Warp a white mask to get coverage (1.0 = valid source pixel, 0.0 = out-of-footprint)
    white_mask = np.ones((y1 - y0, x1 - x0), dtype=np.float32)
    coverage = cv2.warpPerspective(white_mask, M_crop2out, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    
    return warped, coverage

# Load config.json for timeline parameters
import json as _json
_CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
with open(_CONFIG_PATH) as _f:
    _CFG = _json.load(_f)
_TL = _CFG["timeline"]

# Reference sky centers from registration.json
REF_CENTER_XI = -110.05      # Hubble/Trapezium center
REF_CENTER_ETA = -84.43
ORION_BAR_XI = 143.626       # Theta2 Ori A / Orion Bar
ORION_BAR_ETA = -38.539
ROMAN_CENTER_XI = 290.22     # Roman's own registration center
ROMAN_CENTER_ETA = 910.30

# JWST footprint: ξ∈[39.5,179.2], η∈[-118.6,7.3]
# At Orion Bar center (143.6, -38.5), max safe FOV ≈ 71 (half_w ≤ 179.2 - 143.6 = 35.6)
# Use Orion Bar as hold center with clamped FOV
JWST_CENTER_XI = 143.626
JWST_CENTER_ETA = -38.539
JWST_MAX_FOV = 71.0

EPOCHS = [
    {
        "id": "draper",
        "year": "1880",
        "title": "HENRY DRAPER · 11-IN REFRACTOR",
        "subtitle": "First Astrophotograph of Orion Nebula · 51 min Wet Collodion",
        "band": "OPTICAL (BLUE-SENSITIVE PLATE)",
        "center": (REF_CENTER_XI, REF_CENTER_ETA),  # Trapezium-aligned (fits footprint)
        "fov_start": 640.0,
        "fov_end": 580.0,
        "hold_s": _TL.get("draper_hold_s", 3.5),
        "trans_s": _TL.get("dissolve_s", 2.5),
        "grade": "plate_sepia",
        "note": "Tier C historical — registration approximate",
    },
    {
        "id": "common",
        "year": "1883",
        "title": "A. A. COMMON · 36-IN REFLECTOR",
        "subtitle": "Silver-on-Glass Dry Plate · Reveals Faint Outer Filaments",
        "band": "OPTICAL (PHOTOGRAPHIC PLATE)",
        "center": (REF_CENTER_XI, REF_CENTER_ETA),  # Trapezium-aligned (fits footprint)
        "fov_start": 560.0,
        "fov_end": 500.0,
        "hold_s": _TL.get("standard_hold_s", 2.0),
        "trans_s": _TL.get("dissolve_s", 2.5),
        "grade": "plate_silver",
        "note": "Tier C historical — registration approximate",
    },
    {
        "id": "hubble",
        "year": "2006",
        "title": "HUBBLE SPACE TELESCOPE · ACS/WFC",
        "subtitle": "Sharpest Visible-Light Mosaic of the Trapezium & Ionization Front",
        "band": "VISIBLE + H-ALPHA (0.43-0.85 um)",
        "center": (REF_CENTER_XI, REF_CENTER_ETA),
        "fov_start": 400.0,
        "fov_end": 330.0,
        "hold_s": _TL.get("standard_hold_s", 2.0),
        "trans_s": _TL.get("dissolve_s", 2.5),
        "grade": "modern_bal",
    },
    {
        "id": "spitzer",
        "year": "2006",
        "title": "SPITZER SPACE TELESCOPE · IRAC",
        "subtitle": "Infrared Dust Glow & Embedded Protostars Behind Dark Clouds",
        "band": "MID-INFRARED (3.6-8.0 um)",
        "center": (ORION_BAR_XI, ORION_BAR_ETA),  # Orion Bar aligned
        "fov_start": 500.0,
        "fov_end": 430.0,
        "hold_s": _TL.get("standard_hold_s", 2.0),
        "trans_s": _TL.get("dissolve_s", 2.5),
        "grade": "modern_ir",
        "trans_center": (ORION_BAR_XI, ORION_BAR_ETA),  # Lock transition center to Orion Bar
    },
    {
        "id": "jwst",
        "year": "2023",
        "title": "JAMES WEBB SPACE TELESCOPE · NIRCam",
        "subtitle": "Orion Bar Photodissociation Region & Protoplanetary Disks",
        "band": "NEAR-INFRARED (1.4-4.8 um)",
        "center": (ORION_BAR_XI, ORION_BAR_ETA),  # Orion Bar centered
        "fov_start": JWST_MAX_FOV,
        "fov_end": JWST_MAX_FOV,
        "hold_s": _TL.get("jwst_extra_hold_s", 2.5) + _TL.get("standard_hold_s", 2.0),
        "trans_s": 0.0,  # NO crossfade to Roman - disjoint footprints
        "grade": "modern_bal",
    },
    {
        "id": "roman",
        "year": "2026",
        "title": "NANCY GRACE ROMAN SPACE TELESCOPE · WFI",
        "subtitle": "Wide-Field High-Resolution Survey of the Greater M42 Complex",
        "band": "NEAR-INFRARED WIDE FIELD",
        "center": (ORION_BAR_XI, ORION_BAR_ETA),  # START at Orion Bar for clean handoff from JWST
        "fov_start": 571.0,  # Roman's max FOV at Orion Bar
        "fov_end": 1140.0,
        "hold_s": _TL.get("zoom_out_s", 8.0),  # Zoom out from Orion Bar to wide field
        "trans_s": 0.0,
        "grade": "modern_bal",
        "zoom_center": (ROMAN_CENTER_XI, ROMAN_CENTER_ETA),  # Zoom target: Roman's native center
    },
]


def quintic_ease(t):
    t = max(0.0, min(1.0, float(t)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def get_font(size=22, bold=False):
    candidates = [
        "/system/fonts/Roboto-Bold.ttf" if bold else "/system/fonts/Roboto-Regular.ttf",
        "/system/fonts/NotoSans-Bold.ttf" if bold else "/system/fonts/NotoSans-Regular.ttf",
        "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
        if bold
        else "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def compute_master_lut(mips, reg_plates, reference_pid="hubble"):
    """Compute a single master LUT from the reference plate (Hubble) for all plates."""
    ref_meta = mips[reference_pid]
    mid_idx = len(ref_meta["levels"]) // 2
    lv = ref_meta["levels"][mid_idx]
    arr = np.load(lv["file"], mmap_mode="r")
    step = max(1, min(arr.shape[0], arr.shape[1]) // 512)
    sample = np.asarray(arr[::step, ::step, :], dtype=np.float32) / 255.0
    del arr

    luma = 0.299 * sample[:, :, 0] + 0.587 * sample[:, :, 1] + 0.114 * sample[:, :, 2]
    nz = luma[luma > 0.005]
    if nz.size < 64:
        nz = luma.ravel()
    lo = float(np.percentile(nz, 2.0))
    hi = float(np.percentile(nz, 99.6))
    if hi <= lo + 1e-4:
        lo, hi = 0.0, 1.0

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    xn = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    k = 1.2  # Very soft asinh stretch to protect highlight cores
    stretched = np.clip(np.arcsinh(k * xn) / math.asinh(k), 0.0, 1.0)

    master_lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        # Very soft highlight roll-off: **0.65 compresses highlights early
        master_lut[:, c] = np.clip((stretched ** 0.65) * 250.0 + 3.0, 0, 255).astype(np.uint8)
    return master_lut, (lo, hi)

def compute_plate_lut(mip_meta, master_lo_hi, grade_mode):
    """Compute per-plate LUT matched to master histogram range."""
    mid_idx = len(mip_meta["levels"]) // 2
    lv = mip_meta["levels"][mid_idx]
    arr = np.load(lv["file"], mmap_mode="r")
    step = max(1, min(arr.shape[0], arr.shape[1]) // 512)
    sample = np.asarray(arr[::step, ::step, :], dtype=np.float32) / 255.0
    del arr

    luma = 0.299 * sample[:, :, 0] + 0.587 * sample[:, :, 1] + 0.114 * sample[:, :, 2]
    nz = luma[luma > 0.005]
    if nz.size < 64:
        nz = luma.ravel()
    lo = float(np.percentile(nz, 2.0))
    hi = float(np.percentile(nz, 99.6))
    if hi <= lo + 1e-4:
        lo, hi = 0.0, 1.0

    # Map plate's [lo,hi] to master's [lo,hi] in linear space, then apply master stretch
    master_lo, master_hi = master_lo_hi
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    # Normalize to plate's range
    xn = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    # Remap to master's range
    xn_mapped = xn * (master_hi - master_lo) + master_lo
    # Apply master asinh stretch (k=1.2 for very soft highlights)
    k = 1.2
    stretched = np.clip(np.arcsinh(k * xn_mapped) / math.asinh(k), 0.0, 1.0)

    lut = np.zeros((256, 3), dtype=np.uint8)
    if grade_mode == "plate_sepia":
        # Very soft highlight roll-off to protect cores
        lut[:, 0] = np.clip((stretched ** 0.58) * 246.0 + 6.0, 0, 255).astype(np.uint8)
        lut[:, 1] = np.clip((stretched ** 0.62) * 228.0 + 4.0, 0, 255).astype(np.uint8)
        lut[:, 2] = np.clip((stretched ** 0.68) * 196.0 + 3.0, 0, 255).astype(np.uint8)
    elif grade_mode == "plate_silver":
        lut[:, 0] = np.clip((stretched ** 0.60) * 242.0 + 5.0, 0, 255).astype(np.uint8)
        lut[:, 1] = np.clip((stretched ** 0.62) * 240.0 + 5.0, 0, 255).astype(np.uint8)
        lut[:, 2] = np.clip((stretched ** 0.65) * 234.0 + 6.0, 0, 255).astype(np.uint8)
    elif grade_mode == "modern_ir":
        lut[:, 0] = np.clip((stretched ** 0.55) * 252.0 + 3.0, 0, 255).astype(np.uint8)
        lut[:, 1] = np.clip((stretched ** 0.58) * 248.0 + 3.0, 0, 255).astype(np.uint8)
        lut[:, 2] = np.clip((stretched ** 0.62) * 245.0 + 3.0, 0, 255).astype(np.uint8)
    else:
        for c in range(3):
            lut[:, c] = np.clip((stretched ** 0.65) * 250.0 + 3.0, 0, 255).astype(np.uint8)
    return lut

def choose_mip_level(mip_meta, native_arcsec_per_px, fov_arcsec, out_w):
    """Pick mip level where native pixels per output pixel ≈ 1.0."""
    native_w = fov_arcsec / native_arcsec_per_px
    nat_per_out = native_w / out_w
    # Target scale ≈ nat_per_out, but clamp to available levels
    best_lv = mip_meta["levels"][0]
    best_diff = float("inf")
    for lv in mip_meta["levels"]:
        # Effective native px per out px at this level
        eff = nat_per_out / lv["scale"]
        # Prefer eff close to 1.0, slight oversampling (eff > 1) is OK
        diff = abs(eff - 1.0) if eff >= 0.5 else float("inf")
        if diff < best_diff:
            best_diff = diff
            best_lv = lv
    return best_lv


def apply_lut_rgb(rgb_u8, lut):
    out = np.empty_like(rgb_u8)
    out[:, :, 0] = lut[rgb_u8[:, :, 0], 0]
    out[:, :, 1] = lut[rgb_u8[:, :, 1], 1]
    out[:, :, 2] = lut[rgb_u8[:, :, 2], 2]
    return out


def build_timeline(fps):
    frames = []
    for idx, ep in enumerate(EPOCHS):
        n_hold = max(1, int(round(ep["hold_s"] * fps)))
        for f in range(n_hold):
            u = f / max(1, n_hold - 1) if n_hold > 1 else 0.0
            e = quintic_ease(u)
            fov = math.exp(math.log(ep["fov_start"]) * (1.0 - e) + math.log(ep["fov_end"]) * e)
            
            # Handle Roman's zoom from Orion Bar to its native center
            if ep.get("zoom_center") is not None:
                zoom_cx, zoom_cy = ep["zoom_center"]
                cx = ep["center"][0] * (1.0 - e) + zoom_cx * e
                cy = ep["center"][1] * (1.0 - e) + zoom_cy * e
            else:
                cx = ep["center"][0]
                cy = ep["center"][1]
            
            fade_frames = max(1, int(round(0.6 * fps)))
            alpha = min(1.0, f / fade_frames, (n_hold - 1 - f) / fade_frames)
            frames.append({
                "mode": "hold",
                "idx_a": idx,
                "idx_b": None,
                "blend": 0.0,
                "cx": cx,
                "cy": cy,
                "fov": fov,
                "hud_idx": idx,
                "hud_alpha": max(0.0, alpha),
            })
        if ep["trans_s"] > 0 and idx + 1 < len(EPOCHS):
            nxt = EPOCHS[idx + 1]
            n_tr = max(1, int(round(ep["trans_s"] * fps)))
            # Use trans_center if defined (for locked-center transitions like Spitzer->JWST)
            trans_cx = ep.get("trans_center", (None, None))[0]
            trans_cy = ep.get("trans_center", (None, None))[1]
            use_locked_center = trans_cx is not None and trans_cy is not None
            for f in range(n_tr):
                u = f / max(1, n_tr - 1) if n_tr > 1 else 0.0
                e = quintic_ease(u)
                if use_locked_center:
                    # Keep center fixed, only interpolate FOV
                    cx = trans_cx
                    cy = trans_cy
                else:
                    # Standard center interpolation
                    cx = ep["center"][0] * (1.0 - e) + nxt["center"][0] * e
                    cy = ep["center"][1] * (1.0 - e) + nxt["center"][1] * e
                fov = math.exp(math.log(ep["fov_end"]) * (1.0 - e) + math.log(nxt["fov_start"]) * e)
                frames.append({
                    "mode": "trans",
                    "idx_a": idx,
                    "idx_b": idx + 1,
                    "blend": e,
                    "cx": cx,
                    "cy": cy,
                    "fov": fov,
                    "hud_idx": idx if e < 0.5 else idx + 1,
                    "hud_alpha": 0.0,
                })
    return frames


def prebuild_hud_overlays(out_w, out_h, reg_plates):
    """Q5: Unboxed minimal HUD — object title, era, era dots, arcmin scale bar, subtle gradient."""
    scale = out_h / 1080.0
    
    # Font sizes scaled for 1080p baseline
    f_obj = get_font(max(18, int(round(28 * scale))), bold=True)      # Object title
    f_era = get_font(max(14, int(round(22 * scale))), bold=True)      # Era/year
    f_sub = get_font(max(11, int(round(16 * scale))), bold=False)     # Subtitle
    f_meta = get_font(max(9, int(round(13 * scale))), bold=False)     # Scale bar
    
    # Era order for dots
    era_order = [ep["id"] for ep in EPOCHS]
    
    overlays = []
    for ep_idx, ep in enumerate(EPOCHS):
        pid = ep["id"]
        fov_min = ep["fov_end"] / 60.0
        canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        
        # Subtle bottom gradient (height ~15% of frame)
        grad_h = int(round(out_h * 0.15))
        grad_y0 = out_h - grad_h
        for y in range(grad_h):
            alpha = int(120 * (y / grad_h) ** 1.5)  # Fade up from bottom
            draw.line([(0, grad_y0 + y), (out_w, grad_y0 + y)], fill=(0, 0, 0, alpha))
        
        pad_x = int(round(40 * scale))
        pad_y = int(round(24 * scale))
        tx = pad_x
        ty = out_h - pad_y - int(round(100 * scale))  # Baseline for text stack
        
        # Object title (top of HUD stack)
        obj_title = "The Orion Nebula (M42)"
        draw.text((tx, ty), obj_title, fill=(255, 255, 255, 230), font=f_obj)
        ty += int(round(34 * scale))
        
        # Era + Year
        era_line = f"{ep['year']}  -  {ep['title']}"
        draw.text((tx, ty), era_line, fill=(200, 220, 255, 230), font=f_era)
        ty += int(round(28 * scale))
        
        # Subtitle (instrument/band)
        draw.text((tx, ty), ep["subtitle"], fill=(180, 200, 230, 210), font=f_sub)
        ty += int(round(60 * scale))  # Extra breathing room before era dots
        
        # Era dots (6 dots, current highlighted)
        dot_r = max(3, int(round(5 * scale)))
        dot_spacing = max(8, int(round(14 * scale)))
        dots_x = tx
        dots_y = ty + int(round(8 * scale))
        for i, eid in enumerate(era_order):
            cx = dots_x + i * dot_spacing
            if i == ep_idx:
                fill = (100, 200, 255, 255)  # Current era: bright cyan
                r = dot_r + 1
            else:
                fill = (80, 100, 140, 180)   # Other eras: dim
                r = dot_r
            draw.ellipse([cx - r, dots_y - r, cx + r, dots_y + r], fill=fill)
        ty += int(round(70 * scale))  # Extra breathing room before scale bar
        
        # Arcminute scale bar (bottom-left)
        scale_arcmin = fov_min
        bar_len_arcmin = 5.0  # 5 arcmin bar
        bar_len_px = int(round((bar_len_arcmin / scale_arcmin) * out_w))
        bar_len_px = min(bar_len_px, int(out_w * 0.3))
        bar_y = out_h - pad_y - int(round(8 * scale))
        draw.line([(tx, bar_y), (tx + bar_len_px, bar_y)], fill=(200, 220, 255, 220), width=max(2, int(round(2 * scale))))
        # Tick marks
        draw.line([(tx, bar_y - int(round(6 * scale))), (tx, bar_y + int(round(6 * scale)))], fill=(200, 220, 255, 220), width=max(1, int(round(1.5 * scale))))
        draw.line([(tx + bar_len_px, bar_y - int(round(6 * scale))), (tx + bar_len_px, bar_y + int(round(6 * scale)))], fill=(200, 220, 255, 220), width=max(1, int(round(1.5 * scale))))
        draw.text((tx, bar_y - int(round(22 * scale))), f"{bar_len_arcmin:.0f}'", fill=(180, 200, 230, 200), font=f_meta)
        
        rgba = np.asarray(canvas, dtype=np.uint8)
        rgb = rgba[:, :, :3].astype(np.float32)
        alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
        overlays.append((rgb, alpha))
    return overlays


def load_assets(out_w, out_h):
    reg_path = os.path.join(BASE_DIR, "registration.json")
    if not os.path.exists(reg_path):
        reg_path = os.path.join(BASE_DIR, "work", "registration.json")
    with open(reg_path) as f:
        reg = json.load(f)

    mips = {}
    mip_arrays = {}
    Hs = {}
    luts = {}
    plate_luma = {}  # For Q3/Q6: luminance matching at transitions
    
    # First pass: load all mips and arrays
    for ep in EPOCHS:
        pid = ep["id"]
        rec = reg["plates"][pid]
        if rec.get("status") != "OK":
            raise RuntimeError(f"Plate {pid} is not OK in registration.json")
        meta_p = os.path.join(BASE_DIR, "work", f"mip_{pid}", "mip_meta.json")
        with open(meta_p) as f:
            mips[pid] = json.load(f)
        
        native_sc = rec["native_arcsec_per_px"]
        fov_repr = (ep["fov_start"] + ep["fov_end"]) * 0.5
        chosen_lv = choose_mip_level(mips[pid], native_sc, fov_repr, out_w)
        print(f"  {pid}: using mip level {chosen_lv['level']} (scale={chosen_lv['scale']:.1f}x, {chosen_lv['w']}x{chosen_lv['h']}) for FOV~{fov_repr:.0f}")
        mip_arrays[pid] = np.load(chosen_lv["file"], mmap_mode="r")
        Hs[pid] = np.array(rec["H_pix2sky"], dtype=np.float64)
    
    # Q3: Compute master LUT from Hubble (reference plate)
    master_lut, master_lo_hi = compute_master_lut(mips, reg["plates"], "hubble")
    
    # Second pass: compute per-plate LUTs matched to master, and mean luminance
    for ep in EPOCHS:
        pid = ep["id"]
        luts[pid] = compute_plate_lut(mips[pid], master_lo_hi, ep["grade"])
        
        # Compute mean luminance of a representative frame for transition matching
        # Sample at hold center, mid FOV
        mid_fov = (ep["fov_start"] + ep["fov_end"]) * 0.5
        test_img, _ = sample_sky_patch(mips[pid], mip_arrays[pid], Hs[pid],
                                        ep["center"][0], ep["center"][1], mid_fov, 320, 180)
        test_img = apply_lut_rgb(test_img, luts[pid])
        luma = 0.299 * test_img[:,:,0] + 0.587 * test_img[:,:,1] + 0.114 * test_img[:,:,2]
        plate_luma[pid] = float(np.mean(luma))
        print(f"  {pid}: mean_luma={plate_luma[pid]:.1f} (for transition matching)")
    
    return reg["plates"], mips, mip_arrays, Hs, luts, plate_luma


def render_frame(item, out_w, out_h, mips, mip_arrays, Hs, luts, overlays, plate_luma=None):
    ep_a = EPOCHS[item["idx_a"]]
    pid_a = ep_a["id"]
    img_a, cov_a = sample_sky_patch(mips[pid_a], mip_arrays[pid_a], Hs[pid_a], item["cx"], item["cy"], item["fov"], out_w, out_h)
    img_a = apply_lut_rgb(img_a, luts[pid_a])
    if item["mode"] == "trans" and item["idx_b"] is not None:
        ep_b = EPOCHS[item["idx_b"]]
        pid_b = ep_b["id"]
        img_b, cov_b = sample_sky_patch(mips[pid_b], mip_arrays[pid_b], Hs[pid_b], item["cx"], item["cy"], item["fov"], out_w, out_h)
        img_b = apply_lut_rgb(img_b, luts[pid_b])
        w_b = float(item["blend"])
        
        # Q3/Q6: Luminance-matched cross-fade
        if plate_luma and pid_a in plate_luma and pid_b in plate_luma:
            luma_a = plate_luma[pid_a]
            luma_b = plate_luma[pid_b]
            if luma_a > 0 and luma_b > 0:
                gain = luma_a / luma_b
                img_b = np.clip(img_b.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        
        # Use coverage masks to avoid hard edges from out-of-footprint sampling
        # Weight plate B by its coverage * blend weight, plate A by its coverage * (1-blend)
        # Then normalize so total weight = 1 where at least one plate has coverage
        w_a = (1.0 - w_b) * cov_a
        w_b_eff = w_b * cov_b
        w_sum = w_a + w_b_eff
        # Where both have zero coverage, avoid div/0; keep plate A (will be black anyway)
        mask = w_sum > 1e-4
        frame = np.zeros_like(img_a, dtype=np.float32)
        if np.any(mask):
            frame[mask] = (img_a[mask].astype(np.float32) * w_a[mask, np.newaxis] + 
                           img_b[mask].astype(np.float32) * w_b_eff[mask, np.newaxis]) / w_sum[mask, np.newaxis]
        # Where only plate A has coverage, use plate A
        only_a = (cov_a > 1e-4) & (cov_b <= 1e-4)
        if np.any(only_a):
            frame[only_a] = img_a[only_a].astype(np.float32)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    else:
        frame = img_a
    ha = item["hud_alpha"]
    if ha > 0.01:
        ov_rgb, ov_a = overlays[item["hud_idx"]]
        a = ov_a * ha
        frame = np.clip(frame.astype(np.float32) * (1.0 - a) + ov_rgb * a, 0, 255).astype(np.uint8)
    return frame


def run_jitter_audit(mips, mip_arrays, Hs, luts, plate_luma, out_png):
    tl = build_timeline(60)
    # Only audit hold frames (camera should be perfectly steady in sky coords)
    hold_indices = [i for i, f in enumerate(tl) if f["mode"] == "hold"]
    if not hold_indices:
        raise RuntimeError("No hold frames in timeline")
    
    # Group contiguous hold segments
    segments = []
    seg_start = hold_indices[0]
    for i in range(1, len(hold_indices)):
        if hold_indices[i] != hold_indices[i-1] + 1:
            segments.append((seg_start, hold_indices[i-1]))
            seg_start = hold_indices[i]
    segments.append((seg_start, hold_indices[-1]))
    
    max_hold_accel = 0.0
    for seg_start, seg_end in segments:
        if seg_end - seg_start < 3:
            continue  # need at least 3 frames for acceleration
        cxs = np.array([tl[i]["cx"] for i in range(seg_start, seg_end+1)], dtype=np.float64)
        cys = np.array([tl[i]["cy"] for i in range(seg_start, seg_end+1)], dtype=np.float64)
        fovs = np.array([tl[i]["fov"] for i in range(seg_start, seg_end+1)], dtype=np.float64)
        out_scale = fovs / 1920.0
        vx = np.diff(cxs) / out_scale[:-1]
        vy = np.diff(cys) / out_scale[:-1]
        ax = np.diff(vx)
        ay = np.diff(vy)
        seg_max = float(np.max(np.hypot(ax, ay)))
        max_hold_accel = max(max_hold_accel, seg_max)
    
    # Also compute overall timeline max_accel for reporting
    cxs_all = np.array([f["cx"] for f in tl], dtype=np.float64)
    cys_all = np.array([f["cy"] for f in tl], dtype=np.float64)
    fovs_all = np.array([f["fov"] for f in tl], dtype=np.float64)
    out_scale_all = fovs_all / 1920.0
    vx_all = np.diff(cxs_all) / out_scale_all[:-1]
    vy_all = np.diff(cys_all) / out_scale_all[:-1]
    ax_all = np.diff(vx_all)
    ay_all = np.diff(vy_all)
    max_accel_all = float(np.max(np.hypot(ax_all, ay_all)))
    
    star_xi, star_eta = 143.626, -38.539
    patches = []
    for pid in ("hubble", "jwst", "roman"):
        p, _ = sample_sky_patch(mips[pid], mip_arrays[pid], Hs[pid], star_xi, star_eta, 40.0, 240, 240)  # plate_luma not needed for audit
        p = apply_lut_rgb(p, luts[pid])
        cv2.line(p, (110, 120), (130, 120), (0, 255, 180), 1)
        cv2.line(p, (120, 110), (120, 130), (0, 255, 180), 1)
        cv2.putText(p, pid.upper(), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 240, 120), 2)
        patches.append(p)
    strip = np.hstack(patches)
    footer = np.zeros((70, strip.shape[1], 3), dtype=np.uint8)
    cv2.putText(
        footer,
        f"JITTER AUDIT | Frames={len(tl)} | Hold Max Accel={max_hold_accel:.5f} px/f^2 (PASS < 0.05) | Total Max={max_accel_all:.5f}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (140, 255, 170),
        1,
    )
    cv2.putText(
        footer,
        "Star-Pin Verification: Theta2 Ori A centered across Hubble | JWST | Roman",
        (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (210, 220, 235),
        1,
    )
    audit_img = np.vstack([strip, footer])
    Image.fromarray(audit_img).save(out_png)
    print(f"JITTER AUDIT | frames={len(tl)} | hold_max_accel={max_hold_accel:.5f} px/frame^2 | total_max={max_accel_all:.5f} | saved={out_png}")
    if max_hold_accel >= 0.05:
        raise RuntimeError(f"Camera jitter exceeded threshold during hold: {max_hold_accel:.5f}")


def encode_video(timeline, out_w, out_h, fps, out_mp4, reg_plates, mips, mip_arrays, Hs, luts, plate_luma, crf=16, max_frames=None):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    overlays = prebuild_hud_overlays(out_w, out_h, reg_plates)
    seq = timeline[:max_frames] if max_frames else timeline
    total = len(seq)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium" if crf <= 18 else "veryfast",
        "-crf",
        str(crf),
        "-profile:v",
        "high",
        "-level",
        "4.2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    report_every = max(1, total // 10)
    for idx, item in enumerate(seq):
        frame = render_frame(item, out_w, out_h, mips, mip_arrays, Hs, luts, overlays, plate_luma)
        proc.stdin.write(frame.tobytes())
        if (idx + 1) % report_every == 0 or (idx + 1) == total:
            dt = max(time.time() - t0, 1e-6)
            rate = (idx + 1) / dt
            eta = (total - (idx + 1)) / max(rate, 1e-6)
            print(f"  [{idx+1}/{total}] {100.0*(idx+1)/total:5.1f}% | {rate:5.2f} fps | ETA {eta:5.1f}s", flush=True)
        if (idx + 1) % 300 == 0:
            gc.collect()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    elapsed = time.time() - t0
    sz_mb = os.path.getsize(out_mp4) / (1024.0 * 1024.0)
    print(f"DONE -> {out_mp4} | frames={total} | {total/max(elapsed,1e-6):.2f} fps | {elapsed:.1f}s | {sz_mb:.2f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--jitter", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        tl = build_timeline(60)
        assert len(tl) > 1000, "Timeline too short"
        assert abs(quintic_ease(0.0)) < 1e-9 and abs(quintic_ease(1.0) - 1.0) < 1e-9
        reg_plates, mips, mip_arrays, Hs, luts, plate_luma = load_assets(640, 360)
        ov = prebuild_hud_overlays(640, 360, reg_plates)
        fr = render_frame(tl[0], 640, 360, mips, mip_arrays, Hs, luts, ov, plate_luma)
        assert fr.shape == (360, 640, 3) and fr.dtype == np.uint8
        print(f"04_render_video.py --selftest: OK (timeline={len(tl)} frames @ 60fps = {len(tl)/60.0:.2f}s)")
        return
    if args.jitter:
        reg_plates, mips, mip_arrays, Hs, luts, plate_luma = load_assets(1920, 1080)
        run_jitter_audit(mips, mip_arrays, Hs, luts, plate_luma, "/sdcard/Download/M42_Jitter_Audit.png")
    if args.benchmark:
        reg_plates, mips, mip_arrays, Hs, luts, plate_luma = load_assets(1920, 1080)
        print("=== BENCHMARK: 180 frames @ 1920x1080 60fps ===")
        tl = build_timeline(60)
        encode_video(
            tl, 1920, 1080, 60,
            os.path.join(BASE_DIR, "work", "bench_1080p60.mp4"),
            reg_plates, mips, mip_arrays, Hs, luts, plate_luma, crf=18, max_frames=180
        )
    if args.preview:
        reg_plates, mips, mip_arrays, Hs, luts, plate_luma = load_assets(960, 540)
        print("=== PREVIEW: Full timeline @ 960x540 30fps ===")
        tl30 = build_timeline(30)
        encode_video(
            tl30, 960, 540, 30,
            "/sdcard/Download/M42_Preview_540p30.mp4",
            reg_plates, mips, mip_arrays, Hs, luts, plate_luma, crf=21
        )
    if args.render:
        reg_plates, mips, mip_arrays, Hs, luts, plate_luma = load_assets(1920, 1080)
        print("=== FINAL MASTER RENDER: Full timeline @ 1920x1080 60fps ===")
        tl60 = build_timeline(60)
        encode_video(
            tl60, 1920, 1080, 60,
            "/sdcard/Movies/M42_Through_Time_1080p60.mp4",
            reg_plates, mips, mip_arrays, Hs, luts, plate_luma, crf=16
        )


if __name__ == "__main__":
    main()
