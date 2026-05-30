#!/usr/bin/env python3
"""
Primary School Classmates Photo Collage Generator
--------------------------------------------------
• Reads all images from a folder (default: ~/Y2025/My Apps/photo_collage/images)
• Deduplicates images by file content hash (MD5)
• Face-aware crop: uses OpenCV to find the face, then frames head + upper body.
  Falls back to a top-biased crop if no face is detected.
• Generates a self-contained collage.html  (16 photos per page)
• Open collage.html in Safari/Chrome, edit names, delete unwanted photos,
  then File → Print → Save as PDF

Usage:
    python3 generate_collage.py
    python3 generate_collage.py /path/to/your/images
"""

import os
import sys
import base64
import hashlib
from pathlib import Path
from io import BytesIO

try:
    from PIL import Image, ImageOps
except ImportError:
    print("Pillow is not installed. Run:  pip install Pillow opencv-python")
    sys.exit(1)

try:
    import cv2
    import numpy as np
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False
    print("⚠  opencv-python not found — falling back to top-biased crop.")
    print("   For better cropping run:  pip install opencv-python\n")

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_IMAGE_FOLDER = Path.home() / "Y2025" / "My Apps" / "photo_collage" / "images"
PHOTO_SIZE           = 300          # px – square thumbnail size
PHOTOS_PER_PAGE      = 16           # 4 × 4 grid
SUPPORTED_EXTS       = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}


# ── Face detector (loaded once) ───────────────────────────────────────────────

_face_cascade = None

def _get_cascade():
    global _face_cascade
    if _face_cascade is None and _CV2_AVAILABLE:
        xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(xml)
    return _face_cascade

# ── Helpers ───────────────────────────────────────────────────────────────────

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _fallback_crop(img: Image.Image) -> Image.Image:
    """No face detected: take the top square of the image.
    Heads are almost always at the top, so this is the safest fallback."""
    w, h  = img.size
    side  = min(w, h)
    left  = (w - side) // 2
    top   = 0                   # start from the very top
    return img.crop((left, top, left + side, top + side))


def smart_crop(img: Image.Image) -> Image.Image:
    """
    Face-aware square crop.
    1. Detect faces with OpenCV Haar cascade.
    2. Pick the largest face.
    3. Build a square crop centred horizontally on the face, with the
       forehead sitting ~15 % from the top (minimal sky / wall above).
    4. Falls back to top-of-image crop if no face is detected.
    """
    if not _CV2_AVAILABLE:
        return _fallback_crop(img)

    cascade = _get_cascade()
    w, h    = img.size

    img_np = np.array(img.convert("RGB"))
    gray   = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

    # Two-pass detection: strict first, then more lenient
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
    if not len(faces):
        faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))

    if not len(faces):
        return _fallback_crop(img)

    # Largest face wins
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])

    # Crop square = 2.5 × face height (head + upper body, not too baggy)
    crop_size = int(fh * 2.5)
    crop_size = max(crop_size, min(w, h) // 3)   # at least a third of image
    crop_size = min(crop_size, min(w, h))          # never exceed image bounds

    # Horizontal: centre on face centre
    face_cx   = fx + fw // 2
    crop_left = max(0, min(face_cx - crop_size // 2, w - crop_size))

    # Vertical: face top sits at 15 % from the top of the crop
    # → tight enough to avoid big empty spaces above the head
    head_room = int(crop_size * 0.15)
    crop_top  = max(0, min(fy - head_room, h - crop_size))

    return img.crop((crop_left, crop_top, crop_left + crop_size, crop_top + crop_size))


def image_to_base64(path: Path) -> str:
    """Open, smart-crop, resize, return base64 JPEG data-URI."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img = smart_crop(img)
        img = img.resize((PHOTO_SIZE, PHOTO_SIZE), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def collect_unique_images(folder: Path):
    """Return list of (path, name) for unique images (dedup by MD5)."""
    seen_hashes = {}
    results     = []
    all_files   = sorted(
        (p for p in folder.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS),
        key=lambda p: p.name.lower()
    )
    for p in all_files:
        h = file_md5(p)
        if h not in seen_hashes:
            seen_hashes[h] = p
            results.append((p, ""))
        else:
            print(f"  Duplicate skipped: {p.name}  (same as {seen_hashes[h].name})")
    return results


# ── HTML generation ───────────────────────────────────────────────────────────

def build_html(photos: list) -> str:
    """Build a self-contained HTML file.
    All cards go into a hidden pool; JavaScript dynamically groups them into
    pages of PHOTOS_PER_PAGE so that deleting photos always produces compact,
    full pages rather than sparse ones.
    """
    cards_html = []
    for idx, (path, _) in enumerate(photos):
        print(f"  Processing [{idx + 1}/{len(photos)}] {path.name} …")
        try:
            data_uri = image_to_base64(path)
        except Exception as e:
            print(f"    ⚠ Could not process {path.name}: {e}")
            data_uri = ""

        # Use filename (without extension) as a stable key so deletions
        # survive re-runs even when photos are added or reordered.
        file_key = path.stem

        cards_html.append(f"""
      <div class="card" id="card-{idx}" data-key="{file_key}">
        <div class="photo-wrap">
          {'<img src="' + data_uri + '" alt="photo" />' if data_uri else '<div class="no-photo">No image</div>'}
          <button class="delete-btn" onclick="deleteCard(this)" title="Remove this photo">✕</button>
        </div>
        <div class="name-wrap">
          <input class="name-field" type="text" placeholder="Name…"
                 data-key="{file_key}" value="" oninput="saveName(this)" />
          <span class="name-print"></span>
        </div>
      </div>""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Class Photo Collage</title>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    background: #e8e8e8;
    color: #222;
  }}

  .toolbar {{
    position: fixed;
    top: 0; left: 0; right: 0;
    z-index: 100;
    background: #1a1a2e;
    color: #fff;
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,.4);
  }}
  .toolbar h1 {{ font-size: 1rem; font-weight: 600; flex: 1; }}
  .btn {{
    border: none; cursor: pointer; border-radius: 6px;
    padding: 7px 16px; font-size: .85rem; font-weight: 600;
    transition: opacity .15s;
  }}
  .btn:hover {{ opacity: .85; }}
  .btn-print   {{ background: #4CAF50; color: #fff; }}
  .btn-restore {{ background: #f57c00; color: #fff; }}
  .btn-reset   {{ background: #e53935; color: #fff; }}
  .btn-save    {{ background: #1565c0; color: #fff; }}
  .saved-msg   {{ font-size: .8rem; color: #a5d6a7; display:none; }}

  .pages-wrap {{ padding: 70px 20px 40px; }}

  .page {{
    background: #fff;
    width: 210mm;
    min-height: 297mm;
    margin: 0 auto 40px;
    padding: 12mm 14mm;
    box-shadow: 0 4px 20px rgba(0,0,0,.2);
    border-radius: 4px;
  }}

  .page-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 2px solid #1a1a2e;
    padding-bottom: 6px;
    margin-bottom: 10px;
  }}
  .page-title {{ font-size: 1.1rem; font-weight: 700; color: #1a1a2e; letter-spacing: .5px; }}
  .page-num   {{ font-size: .8rem; color: #777; }}

  .grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}

  .card {{
    display: flex;
    flex-direction: column;
    align-items: center;
    border: 1px solid #ddd;
    border-radius: 6px;
    overflow: hidden;
    background: #fafafa;
    position: relative;
  }}
  .card-empty {{ border: none !important; background: transparent !important; pointer-events: none; }}

  .photo-wrap {{ position: relative; width: 100%; aspect-ratio: 1 / 1; overflow: hidden; background: #ccc; }}
  .photo-wrap img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}

  .delete-btn {{
    position: absolute;
    top: 5px; right: 5px;
    width: 26px; height: 26px;
    border-radius: 50%;
    border: none;
    background: rgba(200, 30, 30, 0.85);
    color: #fff;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    opacity: 0;
    transition: opacity .18s, transform .18s;
    z-index: 10;
  }}
  .card:hover .delete-btn {{ opacity: 1; }}
  .delete-btn:hover {{ transform: scale(1.15); background: rgba(180,0,0,1); }}

  .no-photo {{
    width: 100%; height: 100%;
    display: flex; align-items: center; justify-content: center;
    font-size: .75rem; color: #777;
  }}

  .name-wrap {{ width: 100%; padding: 5px 6px 6px; text-align: center; }}
  .name-field {{
    width: 100%;
    border: 1px solid #ccc;
    border-radius: 4px;
    padding: 4px 6px;
    font-size: .78rem;
    text-align: center;
    outline: none;
    transition: border-color .2s;
    font-family: inherit;
  }}
  .name-field:focus {{ border-color: #1a1a2e; }}
  .name-print {{ display: none; }}

  @media print {{
    @page {{ size: A4; margin: 12mm 14mm; }}
    .toolbar {{ display: none !important; }}
    #card-pool {{ display: none !important; }}
    .pages-wrap {{ padding: 0; background: none; }}
    .page {{
      width: 100%; min-height: 0; margin: 0; padding: 0;
      box-shadow: none; border-radius: 0;
      page-break-after: always; break-after: page;
    }}
    .page:last-child {{ page-break-after: avoid; break-after: avoid; }}
    .grid {{ gap: 6px; }}
    .card {{ border: 1px solid #bbb; border-radius: 4px; }}
    .delete-btn {{ display: none !important; }}
    .name-field {{ display: none; }}
    .name-print {{
      display: block !important;
      font-size: .75rem; font-weight: 600;
      padding: 4px 4px 5px;
      text-align: center;
      word-break: break-word;
      min-height: 1.4em;
    }}
  }}
</style>
</head>
<body>

<div class="toolbar">
  <h1>📸 Class Photo Collage &nbsp;–&nbsp; {len(photos)} classmates</h1>
  <button class="btn btn-save"    onclick="saveAllNames()">💾 Save Names</button>
  <span   class="saved-msg" id="savedMsg">Saved ✓</span>
  <button class="btn btn-restore" onclick="restoreDeleted()">↺ Restore Deleted</button>
  <button class="btn btn-reset"   onclick="resetNames()">↺ Reset Names</button>
  <button class="btn btn-print"   onclick="window.print()">🖨 Print / Export PDF</button>
</div>

<!-- Hidden pool — all cards live here; JS moves them into pages -->
<div id="card-pool" style="display:none">
{''.join(cards_html)}
</div>

<!-- Pages are built and rebuilt dynamically by buildPages() -->
<div id="pages-wrap" class="pages-wrap"></div>

<script>
  const PER_PAGE       = {PHOTOS_PER_PAGE};
  const LS_NAMES_KEY   = "classmates_names_v1";
  const LS_DELETED_KEY = "classmates_deleted_v1";

  // ── Build (or rebuild) page layout from visible cards ────────────────────
  function buildPages() {{
    const pool    = document.getElementById("card-pool");
    const wrap    = document.getElementById("pages-wrap");
    const deleted = getDeleted();

    // Gather all real cards sorted by original index
    const allCards = Array.from(pool.querySelectorAll(".card[id^='card-']"));
    // Also reclaim any that ended up inside pages from a previous build
    document.querySelectorAll("#pages-wrap .card[id^='card-']")
      .forEach(c => pool.appendChild(c));

    const sorted  = Array.from(pool.querySelectorAll(".card[id^='card-']"))
                        .sort((a,b) => +a.id.split("-")[1] - +b.id.split("-")[1]);
    // Filter by filename key — stable across re-runs
    const visible = sorted.filter(c => !deleted[c.dataset.key]);

    const totalPages = Math.max(1, Math.ceil(visible.length / PER_PAGE));
    wrap.innerHTML   = "";

    for (let p = 0; p < totalPages; p++) {{
      const slice = visible.slice(p * PER_PAGE, (p + 1) * PER_PAGE);

      const pageDiv = document.createElement("div");
      pageDiv.className = "page";
      pageDiv.innerHTML = `
        <div class="page-header">
          <span class="page-title">Class Photo Directory</span>
          <span class="page-num">Page ${{p + 1}} of ${{totalPages}}</span>
        </div>`;

      const grid = document.createElement("div");
      grid.className = "grid";
      slice.forEach(card => grid.appendChild(card));

      // Pad last row to a multiple of 4
      const pad = (4 - (slice.length % 4)) % 4;
      for (let i = 0; i < pad; i++) {{
        const empty = document.createElement("div");
        empty.className = "card card-empty";
        grid.appendChild(empty);
      }}

      pageDiv.appendChild(grid);
      wrap.appendChild(pageDiv);
    }}

    restoreNames();
  }}

  // ── Restore saved names into visible fields ───────────────────────────────
  function restoreNames() {{
    const saved = getSavedNames();
    document.querySelectorAll(".name-field").forEach(inp => {{
      const key = inp.dataset.key;
      inp.value = saved[key] !== undefined ? saved[key] : "";
      syncPrint(inp);
    }});
  }}

  // ── On load ───────────────────────────────────────────────────────────────
  window.addEventListener("DOMContentLoaded", buildPages);

  // ── Delete a card — keyed by filename, not index ──────────────────────────
  function deleteCard(btn) {{
    const card    = btn.closest(".card");
    const key     = card.dataset.key;
    const deleted = getDeleted();
    deleted[key]  = true;
    localStorage.setItem(LS_DELETED_KEY, JSON.stringify(deleted));
    buildPages();
  }}

  // ── Restore all deleted cards ─────────────────────────────────────────────
  function restoreDeleted() {{
    if (!confirm("Bring back all removed photos?")) return;
    localStorage.removeItem(LS_DELETED_KEY);
    buildPages();
  }}

  // ── Save a single name on input ───────────────────────────────────────────
  function saveName(inp) {{
    syncPrint(inp);
    const saved = getSavedNames();
    saved[inp.dataset.key] = inp.value;
    localStorage.setItem(LS_NAMES_KEY, JSON.stringify(saved));
  }}

  // ── Save all names explicitly ─────────────────────────────────────────────
  function saveAllNames() {{
    const data = {{}};
    document.querySelectorAll(".name-field").forEach(inp => {{
      data[inp.dataset.key] = inp.value;
      syncPrint(inp);
    }});
    localStorage.setItem(LS_NAMES_KEY, JSON.stringify(data));
    const msg = document.getElementById("savedMsg");
    msg.style.display = "inline";
    setTimeout(() => msg.style.display = "none", 2000);
  }}

  // ── Clear all names ───────────────────────────────────────────────────────
  function resetNames() {{
    if (!confirm("Clear all names?")) return;
    localStorage.removeItem(LS_NAMES_KEY);
    document.querySelectorAll(".name-field").forEach(inp => {{
      inp.value = "";
      syncPrint(inp);
    }});
  }}

  function syncPrint(inp) {{
    const span = inp.closest(".name-wrap")?.querySelector(".name-print");
    if (span) span.textContent = inp.value;
  }}

  function getSavedNames() {{
    try {{ return JSON.parse(localStorage.getItem(LS_NAMES_KEY) || "{{}}"); }}
    catch {{ return {{}}; }}
  }}

  function getDeleted() {{
    try {{ return JSON.parse(localStorage.getItem(LS_DELETED_KEY) || "{{}}"); }}
    catch {{ return {{}}; }}
  }}
</script>
</body>
</html>
"""


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE_FOLDER

    if not folder.exists():
        print(f"❌  Folder not found: {folder}")
        print("Usage:  python3 generate_collage.py /path/to/images")
        sys.exit(1)

    print(f"\n📂  Scanning: {folder}")
    photos = collect_unique_images(folder)

    if not photos:
        print("❌  No supported images found in that folder.")
        sys.exit(1)

    total_pages = (len(photos) + PHOTOS_PER_PAGE - 1) // PHOTOS_PER_PAGE
    print(f"\n✅  Found {len(photos)} unique photo(s)  →  {total_pages} page(s)")
    if _CV2_AVAILABLE:
        print("🔍  Face detection: ON (OpenCV)")
    else:
        print("🔍  Face detection: OFF (install opencv-python for better cropping)")
    print("\n🎨  Building collage HTML …")

    html    = build_html(photos)
    out_dir = Path(__file__).parent
    out     = out_dir / "collage.html"
    out.write_text(html, encoding="utf-8")

    print(f"\n✨  Done!  Output → {out}")
    print("\nNext steps:")
    print("  1. Open collage.html in Safari or Chrome")
    print("  2. Hover over a photo and click ✕ to remove it from the collage")
    print("  3. Click on any name field to type a name — saves automatically")
    print("  4. Click  🖨 Print / Export PDF  and choose 'Save as PDF'")
    print("  5. Print or share via WhatsApp\n")


if __name__ == "__main__":
    main()
