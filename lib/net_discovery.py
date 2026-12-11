import hashlib
import os
import re
import time
from urllib.parse import urljoin, urlparse
import requests

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
NASA_IMAGES_API = "https://images-api.nasa.gov/search"

def make_session(user_agent):
    s = requests.Session()
    s.headers.update({"User-Agent": user_agent})
    return s

def req_with_retry(session, method, url, retries=3, timeout=30, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            r = session.request(method, url, timeout=timeout, **kwargs)
            if r.status_code in (200, 206):
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            return r
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    if last_err:
        raise last_err
    return r

def lookup_commons_file(session, filename, log):
    title = filename if filename.startswith("File:") else f"File:{filename}"
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|sha1|extmetadata",
        "format": "json",
    }
    try:
        r = req_with_retry(session, "GET", COMMONS_API, params=params, timeout=20)
        data = r.json()
        pages = data.get("query", {}).get("pages", {})
        for pid, pdata in pages.items():
            if pid == "-1" or "imageinfo" not in pdata:
                continue
            ii = pdata["imageinfo"][0]
            ext = ii.get("extmetadata", {})
            clean = lambda k: re.sub(r"<[^>]+>", "", ext.get(k, {}).get("value", "")).strip()
            return {
                "found": True,
                "title": pdata.get("title"),
                "url": ii.get("url"),
                "descriptionurl": ii.get("descriptionurl"),
                "width": ii.get("width"),
                "height": ii.get("height"),
                "size": ii.get("size"),
                "sha1": ii.get("sha1"),
                "date_original": clean("DateTimeOriginal"),
                "date_time": clean("DateTime"),
                "artist": clean("Artist"),
                "credit": clean("Credit"),
                "license": clean("LicenseShortName") or clean("UsageTerms"),
                "description": clean("ImageDescription")[:400],
            }
    except Exception as e:
        log.warning(f"Commons lookup failed for {filename}: {e}")
    return {"found": False, "title": title}

def discover_hubble_heic0601a(session, log):
    page_url = "https://esahubble.org/images/heic0601a/"
    candidates = []
    try:
        r = req_with_retry(session, "GET", page_url, timeout=25)
        if r.status_code == 200:
            html = r.text
            credit_m = re.search(r"Credit:.?</[^>]+>\s<[^>]+>(.*?)</", html, re.S | re.I)
            credit = re.sub(r"<[^>]+>", " ", credit_m.group(1)).strip() if credit_m else "NASA, ESA, M. Robberto (Space Telescope Science Institute/ESA) and the Hubble Space Telescope Orion Treasury Project Team"
            links = re.findall(r'href="([^"]+)"', html, re.I)
            seen = set()
            for href in links:
                full = urljoin(page_url, href)
                if full in seen:
                    continue
                seen.add(full)
                size = head_content_length(session, full)
                ext = os.path.splitext(urlparse(full).path)[1].lower()
                label = "large_jpg" if ("large" in full.lower() and ext in (".jpg", ".jpeg")) else ext.lstrip(".")
                candidates.append({
                    "url": full,
                    "label": label,
                    "ext": ext,
                    "bytes": size,
                    "source_page": page_url,
                    "credit": credit,
                    "license": "CC BY 4.0 (ESA/Hubble)",
                })
    except Exception as e:
        log.warning(f"ESA Hubble scrape error: {e}")
    cm = lookup_commons_file(session, "Orion_Nebula_-_Hubble_2006_mosaic_18000.jpg", log)
    if cm.get("found"):
        candidates.append({
            "url": cm["url"],
            "label": "commons_18000_jpg",
            "ext": ".jpg",
            "bytes": cm.get("size"),
            "source_page": cm.get("descriptionurl"),
            "credit": cm.get("credit") or "NASA, ESA, M. Robberto (STScI/ESA) and the Hubble Space Telescope Orion Treasury Project Team",
            "license": cm.get("license") or "Public domain / CC BY 4.0",
        })
    return candidates

def scrape_nasa_science_asset(session, page_url, fallback_credit, log):
    candidates = []
    try:
        r = req_with_retry(session, "GET", page_url, timeout=25)
        if r.status_code != 200:
            log.warning(f"HTTP {r.status_code} on {page_url}")
            return candidates
        html = r.text
        links = re.findall(r'href="([^"]+)"', html, re.I)
        seen = set()
        for full in links:
            if full in seen or "thumb" in full.lower() or "w_400" in full.lower():
                continue
            seen.add(full)
            size = head_content_length(session, full)
            ext = os.path.splitext(urlparse(full).path)[1].lower()
            candidates.append({
                "url": full,
                "label": os.path.basename(urlparse(full).path),
                "ext": ext,
                "bytes": size,
                "source_page": page_url,
                "credit": fallback_credit,
                "license": "NASA Media Usage Guidelines (Public Domain)",
            })
    except Exception as e:
        log.warning(f"NASA asset scrape failed for {page_url}: {e}")
    return candidates

def search_nasa_images_api(session, query, log):
    out = []
    try:
        r = req_with_retry(session, "GET", NASA_IMAGES_API, params={"q": query, "media_type": "image"}, timeout=20)
        if r.status_code != 200:
            return out
        items = r.json().get("collection", {}).get("items", [])[:5]
        for it in items:
            data = (it.get("data") or [{}])[0]
            href = it.get("href")
            if not href:
                continue
            ar = req_with_retry(session, "GET", href, timeout=15)
            if ar.status_code == 200:
                assets = ar.json()
                orig = [u for u in assets if "~orig." in u or "~large." in u]
                for u in orig[:2]:
                    sz = head_content_length(session, u)
                    out.append({
                        "url": u,
                        "label": f"{data.get('nasa_id','')}_{os.path.basename(urlparse(u).path)}",
                        "ext": os.path.splitext(urlparse(u).path)[1].lower(),
                        "bytes": sz,
                        "source_page": f"nasa.gov{data.get('nasa_id','')}",
                        "credit": data.get("secondary_creator") or data.get("center") or "NASA",
                        "license": "NASA Media Usage Guidelines (Public Domain)",
                    })
    except Exception as e:
        log.warning(f"NASA Images API search failed for '{query}': {e}")
    return out

def head_content_length(session, url):
    try:
        r = req_with_retry(session, "HEAD", url, retries=2, timeout=15, allow_redirects=True)
        cl = r.headers.get("Content-Length")
        return int(cl) if cl and cl.isdigit() else None
    except Exception:
        return None

def download_with_resume(session, url, dest_path, log, max_bytes_guard=1_500_000_000):
    part_path = dest_path + ".part"
    existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    r = req_with_retry(session, "GET", url, headers=headers, stream=True, timeout=45)
    if r.status_code == 416 and existing > 0:
        os.replace(part_path, dest_path)
        return sha256_file(dest_path)
    if r.status_code not in (200, 206):
        raise RuntimeError(f"HTTP {r.status_code} downloading {url}")
    ctype = r.headers.get("Content-Type", "")
    if "text/html" in ctype.lower():
        raise RuntimeError(f"Got HTML instead of image from {url}")
    total_len = r.headers.get("Content-Length")
    if total_len and total_len.isdigit():
        expected = existing + int(total_len) if r.status_code == 206 else int(total_len)
        if expected > max_bytes_guard:
            raise RuntimeError(f"File size {expected / 1e9:.2f} GB exceeds 1.5 GB guard")
    mode = "ab" if (r.status_code == 206 and existing > 0) else "wb"
    h = hashlib.sha256()
    if mode == "ab":
        with open(part_path, "rb") as prev:
            for chunk in iter(lambda: prev.read(1024 * 1024), b""):
                h.update(chunk)
    downloaded = existing if mode == "ab" else 0
    with open(part_path, mode) as f:
        for chunk in r.iter_content(chunk_size=1024 * 512):
            if chunk:
                f.write(chunk)
                h.update(chunk)
                downloaded += len(chunk)
                if downloaded > max_bytes_guard:
                    raise RuntimeError("Exceeded 1.5 GB download guard mid-stream")
    os.replace(part_path, dest_path)
    log.info(f"Downloaded {os.path.basename(dest_path)} ({downloaded / 1e6:.2f} MB)")
    return h.hexdigest()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()