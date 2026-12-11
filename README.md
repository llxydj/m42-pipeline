# M42 Pipeline: Orion Nebula Through Time

A Termux-native (Android/Linux aarch64) pipeline to create a cinematic 1080p60 video transitioning through six historical epochs of Orion Nebula (M42) observations — from Henry Draper's 1880 wet collodion plate to the future Nancy Grace Roman Space Telescope.

## Epochs

| Epoch | Year | Instrument | Band | Center (ξ, η) | FOV |
|-------|------|------------|------|---------------|-----|
| Draper | 1880 | 11" Refractor | Optical (blue-sensitive) | Trapezium (-110", -84") | 640"→580" |
| Common | 1883 | 36" Reflector | Optical (photographic) | Trapezium (-110", -84") | 560"→500" |
| Hubble | 2006 | ACS/WFC | Visible + Hα (0.43-0.85 μm) | Trapezium (-110", -84") | 400"→330" |
| Spitzer | 2006 | IRAC | Mid-IR (3.6-8.0 μm) | Orion Bar (144", -39") | 500"→430" |
| JWST | 2023 | NIRCam | Near-IR (1.4-4.8 μm) | Orion Bar (144", -39") | 71" (fixed) |
| Roman | 2026 | WFI | Near-IR Wide Field | Orion Bar → Roman center | 571"→1140" |

**Coordinates**: Tangent-plane projection (ξ, η in arcsec) about Theta¹ Ori C (RA 83.8186°, Dec -5.3897°), north up, east left.

## Architecture

```
02_fetch_assets.py   → Download & cache source images (Commons, MAST, IRSA)
03_register_plates.py → Astrometric registration (Tier A/B/C) → registration.json
04_render_video.py   → Cinematic render with mip-mapped warping, LUT photometry, HUD
lib/
  mip_builder.py      → Multi-resolution pyramid (OpenCV + NumPy memmap)
  star_catalog.py     → Gaia DR3 / SIMBAD cross-match
  sky_wcs.py          → WCS utilities, footprint polygons
  astro_meta.py       → AVM metadata extraction
  net_discovery.py    → Archive search (MAST, IRSA, Commons)
```

## Key Technical Decisions

- **Physically-aligned transitions**: Crossfades only where plates share valid sky coverage (Spitzer↔JWST at Orion Bar, FOV=71"). JWST→Roman is a hard cut at identical center (disjoint footprints), followed by Roman's 8s zoom-out.
- **Mip-mapped warping**: OpenCV `warpPerspective` with per-frame level selection (native pixels/output pixel ≈ 1.0).
- **Unified photometry**: Master asinh LUT (k=1.2, γ=0.65) from Hubble reference, per-plate histogram-matched → consistent core detail across visible/IR.
- **Coverage-aware blending**: Alpha masks from footprint warping prevent OOB seams during transitions.
- **Minimal HUD**: Unboxed bottom gradient with object title, era, era dots, arcmin scale bar.

## Quick Start (Termux)

```bash
# 1. Install dependencies
pkg install python ffmpeg numpy opencv pillow requests

# 2. Fetch assets (downloads ~50 MB)
python 02_fetch_assets.py

# 3. Register plates (interactive anchor marking for Tier C)
python 03_register_plates.py

# 4. Preview render (540p30, ~3 min)
python 04_render_video.py --preview

# 5. Full render (1080p60, ~45 min)
termux-wake-lock && python 04_render_video.py --render && termux-wake-unlock
```

## Outputs

- `M42_Through_Time_1080p60.mp4` — Final master (1920×1080, 60 fps, 32s, ~40 MB)
- `registration.json` — Plate solutions with footprint polygons
- `mip_*/lvl*.npy` — Memmap pyramids (not in repo)

## Device Requirements

- Android 10+ (Termux)
- aarch64 (tested on OPPO CPH2773)
- ~1 GB free storage
- 2+ GB RAM (229 MB budget enforced)

## License

CC0 / Public Domain for pipeline code. Source images retain their original licenses (NASA/ESA/Commons).

## Credits

- Henry Draper (1880), A.A. Common (1883) — Historical plates via Wikimedia Commons
- Hubble Heritage Team (STScI/NASA) — ACS/WFC mosaic
- Spitzer Space Telescope (NASA/JPL-Caltech) — IRAC
- JWST/NIRCam (NASA/ESA/CSA/STScI) — Orion Bar
- Roman WFI (NASA/GSFC) — Simulated wide field
- Gaia DR3 (ESA) — Astrometric anchors