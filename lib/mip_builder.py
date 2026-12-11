import os
import json
import gc
import math
import numpy as np
import cv2
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

def load_base_image_gray_and_rgb(path, max_dim=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        with Image.open(path) as im:
            w, h = im.size
        flag = cv2.IMREAD_COLOR
        if max_dim and max(w, h) > max_dim * 2:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        bgr = cv2.imread(path, flag)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            del bgr
            return rgb
    with Image.open(path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            lo, hi = np.percentile(arr, [0.1, 99.9])
            arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            u8 = (arr * 255.0).astype(np.uint8)
            return np.stack([u8, u8, u8], axis=-1)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return rgb

def load_gray_f32_from_mip(mip_meta, level=0, target_max=None):
    """Load a mip level as float32 grayscale [0, 1]. If target_max is set, choose level to fit.
    Returns (gray, chosen_level_dict)."""
    if target_max is not None:
        # Choose level where max dimension <= target_max
        for lv in mip_meta["levels"]:
            if max(lv["w"], lv["h"]) <= target_max:
                level = lv["level"]
                break
    chosen = mip_meta["levels"][level]
    mm = np.load(chosen["file"], mmap_mode="r")
    # Convert RGB to grayscale using standard weights
    gray = (0.299 * mm[:, :, 0] + 0.587 * mm[:, :, 1] + 0.114 * mm[:, :, 2]).astype(np.float32) / 255.0
    del mm
    return gray, chosen

def build_disk_mips(plate_id, src_path, out_dir, log):
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "mip_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            return json.load(f)

    with Image.open(src_path) as im:
        orig_w, orig_h = im.size
        mode = im.mode

    levels = []
    # Level 0: write via memmap directly from PIL or cv2 without duplicating buffers
    lvl0_path = os.path.join(out_dir, "lvl0.npy")
    mm0 = np.lib.format.open_memmap(lvl0_path, mode="w+", dtype=np.uint8, shape=(orig_h, orig_w, 3))
    with Image.open(src_path) as im:
        if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            arr = np.asarray(im, dtype=np.float32)
            lo, hi = np.percentile(arr, [0.05, 99.95])
            u8 = (np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
            mm0[:, :, 0] = u8
            mm0[:, :, 1] = u8
            mm0[:, :, 2] = u8
            del arr, u8
        else:
            strip_h = 2048
            for y0 in range(0, orig_h, strip_h):
                y1 = min(orig_h, y0 + strip_h)
                crop = im.crop((0, y0, orig_w, y1)).convert("RGB")
                mm0[y0:y1, :, :] = np.asarray(crop, dtype=np.uint8)
                del crop
    mm0.flush()
    del mm0
    gc.collect()

    levels.append({"level": 0, "scale": 1.0, "w": orig_w, "h": orig_h, "file": lvl0_path})
    cur_w, cur_h = orig_w, orig_h
    lvl_idx = 0
    while max(cur_w, cur_h) > 512:
        prev_path = levels[-1]["file"]
        prev_mm = np.load(prev_path, mmap_mode="r")
        nw, nh = max(1, cur_w // 2), max(1, cur_h // 2)
        nxt_path = os.path.join(out_dir, f"lvl{lvl_idx + 1}.npy")
        nxt_mm = np.lib.format.open_memmap(nxt_path, mode="w+", dtype=np.uint8, shape=(nh, nw, 3))
        strip_out = 1024
        for oy0 in range(0, nh, strip_out):
            oy1 = min(nh, oy0 + strip_out)
            iy0 = oy0 * 2
            iy1 = min(cur_h, oy1 * 2)
            chunk = np.asarray(prev_mm[iy0:iy1, :nw * 2, :])
            if chunk.shape[0] >= 2 and chunk.shape[1] >= 2:
                resized = cv2.resize(chunk, (nw, oy1 - oy0), interpolation=cv2.INTER_AREA)
                nxt_mm[oy0:oy1, :, :] = resized
            del chunk
        nxt_mm.flush()
        del nxt_mm, prev_mm
        gc.collect()
        lvl_idx += 1
        cur_w, cur_h = nw, nh
        levels.append({"level": lvl_idx, "scale": float(2 ** lvl_idx), "w": cur_w, "h": cur_h, "file": nxt_path})

    meta = {"plate_id": plate_id, "orig_w": orig_w, "orig_h": orig_h, "levels": levels}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"Built {len(levels)} mip levels for {plate_id} ({orig_w}x{orig_h})")
    return meta

def sample_sky_patch(mip_meta, H_pix2sky, center_xi, center_eta, fov_w_arcsec, out_w, out_h):
    H_sky2pix = np.linalg.inv(H_pix2sky)
    half_w = 0.5 * fov_w_arcsec
    half_h = half_w * (out_h / float(out_w))
    # Output pixel -> sky (xi, eta), north up (+eta up -> -y), east left (+xi left -> -x)
    M_out2sky = np.array([
        [-fov_w_arcsec / out_w, 0.0, center_xi + half_w],
        [0.0, -fov_w_arcsec / out_w, center_eta + half_h],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    M_out2orig = H_sky2pix @ M_out2sky

    # Determine required native pixels per output pixel
    p0 = cv2.perspectiveTransform(np.array([[[out_w / 2.0, out_h / 2.0]]], dtype=np.float64), M_out2orig)[0, 0]
    px = cv2.perspectiveTransform(np.array([[[out_w / 2.0 + 1.0, out_h / 2.0]]], dtype=np.float64), M_out2orig)[0, 0]
    nat_per_out = max(math.hypot(px[0] - p0[0], px[1] - p0[1]), 1e-6)

    chosen = mip_meta["levels"][0]
    for lv in mip_meta["levels"]:
        if lv["scale"] <= max(1.0, nat_per_out / 1.5):
            chosen = lv
    sc = chosen["scale"]
    S_mip = np.array([[1.0 / sc, 0.0, 0.0], [0.0, 1.0 / sc, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_out2mip = S_mip @ M_out2orig

    out_corners = np.array([[[0, 0]], [[out_w, 0]], [[out_w, out_h]], [[0, out_h]]], dtype=np.float64)
    mip_corners = cv2.perspectiveTransform(out_corners, M_out2mip).reshape(-1, 2)
    x0 = max(0, int(math.floor(np.min(mip_corners[:, 0]))) - 4)
    y0 = max(0, int(math.floor(np.min(mip_corners[:, 1]))) - 4)
    x1 = min(chosen["w"], int(math.ceil(np.max(mip_corners[:, 0]))) + 5)
    y1 = min(chosen["h"], int(math.ceil(np.max(mip_corners[:, 1]))) + 5)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((out_h, out_w, 3), dtype=np.uint8), False

    mm = np.load(chosen["file"], mmap_mode="r")
    crop = np.asarray(mm[y0:y1, x0:x1, :])
    del mm
    T_crop = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_out2crop = T_crop @ M_out2mip
    M_crop2out = np.linalg.inv(M_out2crop)
    interp = cv2.INTER_LANCZOS4 if nat_per_out < 1.0 else cv2.INTER_AREA
    warped = cv2.warpPerspective(crop, M_crop2out, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return warped, True
