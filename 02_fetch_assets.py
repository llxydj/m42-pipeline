import argparse
import json
import logging
import os
import shutil
import sys
import numpy as np

sys.path.insert(0, os.path.expanduser("~/m42/lib"))
from astro_meta import inspect_image_header, parse_avm_xmp, derive_wcs_summary
from net_discovery import (
    make_session, lookup_commons_file, discover_hubble_heic0601a,
    scrape_nasa_science_asset, search_nasa_images_api,
    download_with_resume, sha256_file
)

BASE_DIR = os.path.expanduser("~/m42")
LOCAL_DIRS = [
    "/storage/emulated/0/Download/timeline-task",
    os.path.expanduser("~/storage/downloads/timeline-task"),
]
LOCAL_MAP = {
    "draper": ("Orion_nebula,_Henry_Draper,_1882.jpg", "Orion_nebula,_Henry_Draper,_1882.jpg"),
    "common": ("Orion-Nebula_A_A_Common.jpg", "Orion-Nebula_A_A_Common.jpg"),
    "spitzer": ("ssc2006-16a1.jpg", None),
}

def get_avail_ram_bytes():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 1024 * 1024 * 1024

def memory_plan(w, h, ch, bit_depth, budget_bytes):
    if not w or not h:
        return {"decoded_mb": 0, "strategy": "unknown"}
    bpc = 2 if bit_depth > 8 else 1
    decoded = w * h * ch * bpc
    if decoded <= budget_bytes:
        strat = "direct_load"
    elif decoded <= budget_bytes * 4:
        strat = "imread_reduced_2_or_tiled_mips"
    else:
        strat = "tiled_decode_and_disk_memmap_mips"
    return {
        "decoded_mb": round(decoded / (1024 * 1024), 1),
        "budget_mb": round(budget_bytes / (1024 * 1024), 1),
        "strategy": strat,
    }

def run_selftest(log):
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "test.png")
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(p)
        info = inspect_image_header(p)
        assert info["format"] == "PNG" and info["width"] == 64
        xmp = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="w3.org" xmlns:avm="communicatingastronomy.org"><rdf:Description><avm:ReferenceValue><rdf:Seq><rdf:li>83.818583</rdf:li><rdf:li>-5.389667</rdf:li></rdf:Seq></avm:ReferenceValue><avm:Scale><rdf:Seq><rdf:li>-0.0003333</rdf:li><rdf:li>0.0003333</rdf:li></rdf:Seq></avm:Scale><avm:Rotation>0.0</avm:Rotation></rdf:Description></rdf:RDF></x:xmpmeta>'
        avm = parse_avm_xmp(xmp)
        wcs = derive_wcs_summary(info, avm)
        assert wcs["has_wcs"] and wcs["contains_theta1_ori_c"] is True
        mp = memory_plan(18000, 18000, 3, 8, 250 * 1024 * 1024)
        assert mp["strategy"] == "imread_reduced_2_or_tiled_mips"
    log.info("SELFTEST PASSED")
    print("02_fetch_assets.py --selftest: OK")

def find_local_file(fname):
    for d in LOCAL_DIRS:
        p = os.path.join(d, fname)
        if os.path.isfile(p):
            return p
    return None

def pick_best_candidate(cands, plate_id):
    valid = [c for c in cands if c.get("url") and c.get("ext", "").lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")]
    if not valid:
        return None, []
    def score(c):
        b = c.get("bytes") or 0
        ext = c.get("ext", "")
        if b > 1_500_000_000:
            return -1e12
        s = b
        if plate_id == "hubble" and ext in (".jpg", ".jpeg") and 15_000_000 <= b <= 100_000_000:
            s += 500_000_000
        if plate_id in ("jwst", "roman") and ext in (".tif", ".tiff"):
            s += 300_000_000
        return s
    ranked = sorted(valid, key=score, reverse=True)
    return ranked[0], ranked[:5]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(BASE_DIR, "logs", "02_fetch_assets.log"),
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    log = logging.getLogger("fetch")

    if args.selftest:
        run_selftest(log)
        return

    with open(os.path.join(BASE_DIR, "config.json")) as f:
        cfg = json.load(f)
    with open(os.path.join(BASE_DIR, "urls.json")) as f:
        urls_override = json.load(f)

    avail_ram = get_avail_ram_bytes()
    budget = int(avail_ram * cfg.get("memory_budget_fraction", 0.25))

    session = make_session(cfg["user_agent"])

    manifest = {"avail_ram_mb": round(avail_ram / 1e6, 1), "ram_budget_mb": round(budget / 1e6, 1), "plates": {}}
    report_lines = []

    for pid, (fname, commons_name) in LOCAL_MAP.items():
        override = urls_override.get(pid)
        ext = os.path.splitext(fname)[1].lower()
        dest = os.path.join(BASE_DIR, "manual", f"{pid}{ext}")
        src_path = override if (override and os.path.isfile(override)) else find_local_file(fname)
        if not src_path:
            report_lines.append(f"[MISSING LOCAL] {pid}: {fname} not found")
            continue
        if args.force or not os.path.exists(dest):
            shutil.copy2(src_path, dest)
        digest = sha256_file(dest)
        hdr = inspect_image_header(dest)
        avm = parse_avm_xmp(hdr.get("xmp_raw"))
        wcs = derive_wcs_summary(hdr, avm)
        cm = lookup_commons_file(session, commons_name, log) if commons_name else {"found": False}
        credit = avm.get("Credit") or cm.get("credit") or ("Henry Draper (1880s)" if pid == "draper" else "Andrew Ainslie Common (1883)" if pid == "common" else "NASA/JPL-Caltech/S. T. Megeath (Univ. Toledo)")
        lic = cm.get("license") or "Public Domain"
        size_mb = round(os.path.getsize(dest) / (1024 * 1024), 2)
        if os.path.getsize(dest) < 150 * 1024 and pid in ("draper", "common"):
            report_lines.append(f"[WARN SIZE] {pid} is {size_mb} MB (<150 KB)")
        manifest["plates"][pid] = {
            "status": "OK",
            "local_copy": dest,
            "source": src_path,
            "sha256": digest,
            "size_mb": size_mb,
            "format": hdr["format"],
            "width": hdr["width"],
            "height": hdr["height"],
            "channels": hdr["channels"],
            "bit_depth": hdr["bit_depth"],
            "commons_meta": cm,
            "avm": avm,
            "wcs": wcs,
            "credit": credit,
            "license": lic,
            "memory_plan": memory_plan(hdr["width"], hdr["height"], hdr["channels"], hdr["bit_depth"], budget),
        }
        if pid == "spitzer":
            long_side = max(hdr["width"] or 0, hdr["height"] or 0)
            if long_side < 2500 or not wcs["has_wcs"]:
                ipac_cands = scrape_nasa_science_asset(
                    session,
                    "https://irsa.ipac.caltech.edu/data/SPITZER/Enhanced/ORION_NEBULA/",
                    "NASA/JPL-Caltech/S. T. Megeath (University of Toledo)",
                    log,
                )
                manifest["plates"][pid]["spitzer_upgrade_candidates"] = ipac_cands[:5]
                report_lines.append(f"[SPITZER CHECK] Local is {hdr['width']}x{hdr['height']}, has_wcs={wcs['has_wcs']}. Found {len(ipac_cands)} IPAC candidates.")

    remote_specs = {
        "hubble": lambda: discover_hubble_heic0601a(session, log),
        "jwst": lambda: (
            scrape_nasa_science_asset(
                session,
                "https://webbtelescope.org/contents/media/images/2024/003/01GZK8Q8Q8Q8Q8Q8Q8Q8Q8Q8Q8Q8",
                "NASA, ESA, CSA, E. Dartois, E. Habart, PDRs4All ERS Team",
                log,
            ) + search_nasa_images_api(session, "Orion Bar NIRCam 2023-129b", log)
        ),
        "roman": lambda: (
            scrape_nasa_science_asset(
                session,
                "https://roman.gsfc.nasa.gov/science/images.html",
                "NASA, STScI, Roman Space Telescope",
                log,
            ) + scrape_nasa_science_asset(
                session,
                "https://www.nasa.gov/mission_pages/roman/",
                "NASA, STScI, Roman Space Telescope",
                log,
            ) + search_nasa_images_api(session, "Roman Space Telescope Orion Nebula", log)
        ),
    }

    for pid, discover_fn in remote_specs.items():
        override = urls_override.get(pid)
        if override and os.path.isfile(override):
            ext = os.path.splitext(override)[1].lower()
            dest = os.path.join(BASE_DIR, "manual", f"{pid}{ext}")
            if args.force or not os.path.exists(dest):
                shutil.copy2(override, dest)
            cands = [{"url": override, "ext": ext, "bytes": os.path.getsize(dest), "source_page": "local_override", "credit": "Manual override", "license": "Verify"}]
            best = cands[0]
            top5 = cands
        elif override and override.startswith("http"):
            ext = os.path.splitext(override.split("?")[0])[1].lower() or ".jpg"
            best = {"url": override, "ext": ext, "bytes": None, "source_page": "urls.json", "credit": "Manual URL", "license": "Verify"}
            top5 = [best]
        else:
            cands = discover_fn()
            best, top5 = pick_best_candidate(cands, pid)
        if not best:
            manifest["plates"][pid] = {"status": "MANUAL_URL_NEEDED", "candidates": []}
            report_lines.append(f"[MANUAL URL NEEDED] {pid}: no candidates resolved")
            continue
        ext = best.get("ext") or ".jpg"
        dest = os.path.join(BASE_DIR, "cache", f"{pid}{ext}")
        try:
            if override and os.path.isfile(override):
                digest = sha256_file(dest)
            elif args.force or not os.path.exists(dest):
                digest = download_with_resume(session, best["url"], dest, log)
            else:
                digest = sha256_file(dest)
            size_bytes = os.path.getsize(dest)
            if size_bytes < 500 * 1024:
                report_lines.append(f"[WARN SIZE] {pid} downloaded file is <500 KB ({size_bytes} B)")
            hdr = inspect_image_header(dest)
            avm = parse_avm_xmp(hdr.get("xmp_raw"))
            wcs = derive_wcs_summary(hdr, avm)
            manifest["plates"][pid] = {
                "status": "OK",
                "local_copy": dest,
                "source": best["url"],
                "source_page": best.get("source_page"),
                "top5_candidates": top5,
                "sha256": digest,
                "size_mb": round(size_bytes / (1024 * 1024), 2),
                "format": hdr["format"],
                "width": hdr["width"],
                "height": hdr["height"],
                "channels": hdr["channels"],
                "bit_depth": hdr["bit_depth"],
                "avm": avm,
                "wcs": wcs,
                "credit": avm.get("Credit") or best.get("credit"),
                "license": best.get("license"),
                "memory_plan": memory_plan(hdr["width"], hdr["height"], hdr["channels"], hdr["bit_depth"], budget),
            }
        except Exception as e:
            manifest["plates"][pid] = {"status": "ERROR", "error": str(e), "top5_candidates": top5}
            report_lines.append(f"[ERROR] {pid}: {e}")

    manifest_path = os.path.join(BASE_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    summary = []
    summary.append(f"RAM avail: {manifest['avail_ram_mb']} MB | Budget (25%): {manifest['ram_budget_mb']} MB")
    summary.append("ID | STATUS | WxH | CH/BIT | MB | WCS | THETA1C | SCALE(\"/px) | FOV(')")
    for pid in ["draper", "common", "hubble", "spitzer", "jwst", "roman"]:
        p = manifest["plates"].get(pid, {})
        st = p.get("status", "MISSING")
        if st != "OK":
            summary.append(f"{pid} | {st} | {p.get('error', '')}")
            continue
        w = p.get("wcs", {})
        summary.append(
            f"{pid} | {st} | {p['width']}x{p['height']} | {p['channels']}ch/{p['bit_depth']}b | "
            f"{p['size_mb']} | {w.get('source') or 'NONE'} | {w.get('contains_theta1_ori_c')} | "
            f"{w.get('arcsec_per_px')} | {w.get('fov_arcmin')}"
        )
    for pid in ["draper", "common"]:
        cm = manifest["plates"].get(pid, {}).get("commons_meta", {})
        if cm.get("found"):
            summary.append(f"{pid.upper()} COMMONS DATE: orig='{cm.get('date_original')}' dt='{cm.get('date_time')}' desc='{cm.get('description','')[:120]}'")
        else:
            summary.append(f"{pid.upper()} COMMONS DATE: NOT FOUND")
    summary.extend(report_lines)
    report_path = os.path.join(BASE_DIR, "logs", "stage2_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(summary) + "\n")
    for line in summary[:40]:
        print(line)

if __name__ == "__main__":
    main()