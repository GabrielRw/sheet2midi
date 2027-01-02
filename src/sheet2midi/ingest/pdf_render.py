"""PDF page rendering and horizontal projection system strip cropping."""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Union

_PDFIUM_LOCK = threading.Lock()
DEFAULT_TARGET_WIDTH_PX = 3000
DEFAULT_MAX_EDGE_PX = 6000
DEFAULT_MAX_MEGAPIXELS = 36.0


def compute_safe_render_dpi(
    width_pt: float,
    height_pt: float,
    *,
    dpi: int = 300,
    target_width: int | None = None,
    max_edge_px: int = DEFAULT_MAX_EDGE_PX,
    max_megapixels: float = DEFAULT_MAX_MEGAPIXELS,
    min_dpi: int = 72,
    max_dpi: int = 600,
) -> float:
    """Compute a pixel bomb safe rendering DPI, optionally targeting a normalized page width."""
    w_pt = max(1.0, float(width_pt))
    h_pt = max(1.0, float(height_pt))

    if target_width is not None and target_width > 0:
        desired = (float(target_width) * 72.0) / w_pt
        desired = max(float(min_dpi), min(float(max_dpi), desired))
    else:
        desired = max(1.0, float(dpi))

    w_px = (w_pt * desired) / 72.0
    h_px = (h_pt * desired) / 72.0

    if max_edge_px > 0 and max(w_px, h_px) > float(max_edge_px):
        desired *= float(max_edge_px) / max(w_px, h_px)
        w_px = (w_pt * desired) / 72.0
        h_px = (h_pt * desired) / 72.0

    max_pixels = float(max_megapixels) * 1_000_000.0
    if max_megapixels > 0 and (w_px * h_px) > max_pixels:
        desired *= math.sqrt(max_pixels / (w_px * h_px))

    return max(1.0, round(desired, 4))


def _try_smooth_single_scan_image(page: Any, target_w: int, target_h: int) -> Any | None:
    """Extract and smoothly resample a single full page embedded scan image if upright and axis aligned."""
    try:
        import pypdfium2.raw as pdfium_c  # type: ignore
        from PIL import Image  # type: ignore
    except ImportError:
        return None

    try:
        if int(page.get_rotation()) != 0:
            return None
        objs = list(page.get_objects(max_depth=1))
    except Exception:
        return None

    if len(objs) != 1:
        return None
    obj = objs[0]
    if getattr(obj, "type", None) != getattr(pdfium_c, "FPDF_PAGEOBJ_IMAGE", 3):
        return None

    try:
        mat = obj.get_matrix()
        if not (mat.a > 0 and abs(mat.b) < 1e-6 and abs(mat.c) < 1e-6 and mat.d > 0):
            return None
        page_w, page_h = page.get_size()
        left, bottom, right, top = obj.get_bounds()
        obj_area = max(0.0, (right - left) * (top - bottom))
        page_area = max(1.0, float(page_w) * float(page_h))
        if (obj_area / page_area) < 0.85:
            return None
        bmp = obj.get_bitmap(render=False)
        try:
            pil_img = bmp.to_pil().copy()
        finally:
            if hasattr(bmp, "warn_on_close"):
                bmp.warn_on_close = False
            if hasattr(bmp, "close"):
                bmp.close()
        if pil_img.width < 16 or pil_img.height < 16:
            return None
        resampling = (
            Image.Resampling.LANCZOS
            if (target_w < pil_img.width or target_h < pil_img.height)
            else Image.Resampling.BICUBIC
        )
        return pil_img.resize((max(1, target_w), max(1, target_h)), resampling)
    except Exception:
        return None


def render_pdf_pages(
    pdf_path: Union[str, Path],
    out_dir: Union[str, Path],
    dpi: int = 300,
    pages: list[int] | None = None,
    *,
    target_width: int | None = None,
    max_edge_px: int = DEFAULT_MAX_EDGE_PX,
    max_megapixels: float = DEFAULT_MAX_MEGAPIXELS,
) -> list[Path]:
    """Render PDF pages to PNG files using pypdfium2 or pdftoppm with pixel bomb safety."""
    src = Path(pdf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []

    try:
        import pypdfium2 as pdfium  # type: ignore

        with _PDFIUM_LOCK:
            doc = pdfium.PdfDocument(str(src))
            try:
                total = len(doc)
                target_pages = pages if pages else list(range(1, total + 1))
                for page_num in target_pages:
                    if not (1 <= page_num <= total):
                        continue
                    page = doc[page_num - 1]
                    try:
                        w_pt, h_pt = page.get_size()
                        safe_dpi = compute_safe_render_dpi(
                            w_pt,
                            h_pt,
                            dpi=dpi,
                            target_width=target_width,
                            max_edge_px=max_edge_px,
                            max_megapixels=max_megapixels,
                        )
                        scale = safe_dpi / 72.0
                        target_w = max(1, int(round(w_pt * scale)))
                        target_h = max(1, int(round(h_pt * scale)))
                        img = _try_smooth_single_scan_image(page, target_w, target_h)
                        if img is None:
                            bitmap = page.render(scale=scale)
                            img = bitmap.to_pil()
                        dest = out / f"page-{page_num:03d}.png"
                        img.save(dest)
                        rendered.append(dest)
                    finally:
                        page.close()
            finally:
                doc.close()
        return rendered
    except ImportError:
        pass

    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm:
        cmd = [pdftoppm, "-png", "-r", str(dpi)]
        if pages:
            first, last = min(pages), max(pages)
            cmd.extend(["-f", str(first), "-l", str(last)])
        prefix = out / "page"
        cmd.extend([str(src), str(prefix)])
        subprocess.run(cmd, check=True)
        for p in sorted(out.glob("page-*.png")):
            if pages is None:
                rendered.append(p)
            else:
                stem_num = int(p.stem.split("-")[-1])
                if stem_num in pages:
                    rendered.append(p)
        return rendered

    swift = shutil.which("swift")
    if swift:
        pages_csv = ",".join(str(p) for p in pages) if pages else ""
        scale = dpi / 72.0
        swift_code = (
            "import Foundation\nimport PDFKit\nimport AppKit\n"
            f"let url = URL(fileURLWithPath: {str(src)!r})\n"
            f"let outDir = URL(fileURLWithPath: {str(out)!r})\n"
            "guard let doc = PDFDocument(url: url) else { exit(2) }\n"
            f"let wanted = Set({pages_csv!r}.split(separator: \",\").compactMap {{ Int($0) }})\n"
            f"let scale: CGFloat = {scale:.6f}\n"
            "for idx in 0..<doc.pageCount {\n"
            "  let pn = idx + 1\n"
            "  if !wanted.isEmpty && !wanted.contains(pn) { continue }\n"
            "  guard let page = doc.page(at: idx) else { continue }\n"
            "  let rect = page.bounds(for: .mediaBox)\n"
            "  let w = max(1, Int(ceil(rect.width * scale)))\n"
            "  let h = max(1, Int(ceil(rect.height * scale)))\n"
            "  guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0) else { continue }\n"
            "  NSGraphicsContext.saveGraphicsState()\n"
            "  if let ctx = NSGraphicsContext(bitmapImageRep: rep) {\n"
            "    NSGraphicsContext.current = ctx\n"
            "    NSColor.white.setFill()\n"
            "    NSRect(x: 0, y: 0, width: w, height: h).fill()\n"
            "    let cg = ctx.cgContext\n"
            "    cg.scaleBy(x: scale, y: scale)\n"
            "    page.draw(with: .mediaBox, to: cg)\n"
            "  }\n"
            "  NSGraphicsContext.restoreGraphicsState()\n"
            "  if let data = rep.representation(using: .png, properties: [:]) {\n"
            "    let dest = outDir.appendingPathComponent(String(format: \"page-%03d.png\", pn))\n"
            "    try? data.write(to: dest)\n"
            "  }\n"
            "}\n"
        )
        res = subprocess.run([swift, "-e", swift_code], capture_output=True, text=True)
        if res.returncode == 0:
            found = sorted(out.glob("page-*.png"))
            if found:
                return found

    raise RuntimeError(
        "No PDF renderer available. Install the optional pdf extra "
        "(uv pip install -e '.[pdf]') or install poppler (brew install poppler)."
    )


def _grayscale_histogram_percentile(gray_img: Any, percentile: float) -> int:
    """Compute a grayscale intensity percentile (0..255) directly from a Pillow histogram."""
    hist = gray_img.histogram()
    total = sum(hist[:256])
    if total <= 0:
        return 255
    pct = max(0.0, min(100.0, float(percentile)))
    threshold = (pct / 100.0) * total
    cumulative = 0
    for level in range(256):
        cumulative += hist[level]
        if cumulative >= threshold:
            return level
    return 255


def preprocess_scan_image(
    image_path: Union[str, Path],
    out_path: Union[str, Path],
    autocontrast_cutoff: int = 2,
    *,
    normalize_background: bool = True,
    bg_percentile: float = 92.0,
) -> Path:
    """Enhance faint staff lines, beams, and aged parchment scans before OMR."""
    try:
        from PIL import Image, ImageFilter, ImageOps  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to preprocess scan images. Install with: uv pip install -e '.[pdf]'"
        ) from exc

    img = Image.open(image_path).convert("L")
    if normalize_background:
        bg_level = _grayscale_histogram_percentile(img, bg_percentile)
        if 120 <= bg_level < 250:
            scale = 255.0 / float(bg_level)
            lut = [min(255, int(round(v * scale))) for v in range(256)]
            img = img.point(lut)
    img = ImageOps.autocontrast(img, cutoff=max(0, min(10, int(autocontrast_cutoff))))
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=8))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


def estimate_skew_angle(
    gray_img: Any,
    *,
    max_angle: float = 2.0,
    step: float = 0.25,
) -> float:
    """Estimate mild page skew angle (degrees) by maximizing horizontal projection variance."""
    import numpy as np
    from PIL import Image

    w, h = gray_img.size
    if w < 100 or h < 100:
        return 0.0
    scale = min(1.0, 800.0 / float(max(w, h)))
    small_w = max(64, int(round(w * scale)))
    small_h = max(64, int(round(h * scale)))
    small = gray_img.resize((small_w, small_h), Image.Resampling.BILINEAR) if scale < 1.0 else gray_img

    best_angle = 0.0
    best_score = -1.0
    steps = int(round((2.0 * max_angle) / step))
    for i in range(steps + 1):
        angle = -max_angle + i * step
        rot = small.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
        arr = np.asarray(rot, dtype=np.uint8)
        row_proj = (arr < 185).mean(axis=1)
        score = float(np.var(row_proj))
        if score > best_score:
            best_score = score
            best_angle = angle
    return round(best_angle, 3)


def detect_staff_bands_projection(
    gray_img: Any,
    *,
    min_line_width_frac: float = 0.30,
    min_staff_height: int = 16,
    pad_ratio: float = 1.2,
) -> list[tuple[int, int]]:
    """Detect individual 5 line staff vertical bands via robust staff line peak clustering.

    Immune to inter staff slurs, page dust speckles, crossing stems, and dark scan borders.
    """
    import numpy as np
    from PIL import ImageOps

    norm = ImageOps.autocontrast(gray_img.convert("L"), cutoff=1)
    arr = np.asarray(norm, dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 40 or w < 120:
        return []

    row_dark = (arr < 185).mean(axis=1)
    # Ignore full width dark scan borders (> 96% ink)
    is_staff_row = (row_dark >= min_line_width_frac) & (row_dark <= 0.96)
    active_ys = np.flatnonzero(is_staff_row)
    if active_ys.size == 0:
        return []

    max_gap = max(12, int(h * 0.015))
    max_core_h = max(min_staff_height + 10, int(h * 0.14))
    cores: list[tuple[int, int]] = []
    start = int(active_ys[0])
    prev = start
    for y_val in active_ys[1:]:
        y = int(y_val)
        if (y - prev) > max_gap:
            core_h = prev - start + 1
            if min_staff_height <= core_h <= max_core_h:
                cores.append((start, prev + 1))
            start = y
        prev = y
    core_h = prev - start + 1
    if min_staff_height <= core_h <= max_core_h:
        cores.append((start, prev + 1))

    if not cores:
        return []

    bands: list[tuple[int, int]] = []
    for idx, (c0, c1) in enumerate(cores):
        ch = max(1, c1 - c0)
        pad = max(24, int(round(ch * pad_ratio)))
        top = max(0, c0 - pad)
        bot = min(h, c1 + pad)
        if idx > 0:
            prev_mid = (cores[idx - 1][1] + c0) // 2
            top = max(top, prev_mid)
        if idx + 1 < len(cores):
            next_mid = (c1 + cores[idx + 1][0]) // 2
            bot = min(bot, next_mid)
        if bot > top:
            bands.append((top, bot))
    return bands


def crop_system_strips(
    image_path: Union[str, Path],
    out_dir: Union[str, Path],
    min_gap_px: int = 24,
    ink_threshold: int = 210,
    min_strip_height: int = 80,
) -> list[Path]:
    """Split a rendered sheet music page into individual horizontal system strips."""
    try:
        from PIL import Image  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to crop system strips. Install with: uv pip install -e '.[pdf]'"
        ) from exc

    src = Path(image_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("L")

    # Attempt skew correction and staff core peak clustering first (resists noisy scans)
    try:
        angle = estimate_skew_angle(img)
        work_img = (
            img.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
            if abs(angle) >= 0.25
            else img
        )
        core_bands = detect_staff_bands_projection(work_img)
    except ImportError:
        work_img = img
        core_bands = []

    if core_bands:
        strips: list[Path] = []
        w, _ = work_img.size
        for idx, (top, bot) in enumerate(core_bands, start=1):
            strip = work_img.crop((0, top, w, bot))
            dest = out / f"{src.stem}-sys-{idx:02d}.png"
            strip.save(dest)
            strips.append(dest)
        return strips

    # Fallback: legacy horizontal ink gap splitter for sparse or synthetic fixtures
    w, h = img.size
    pixels = img.load()

    has_ink: list[bool] = []
    min_dark = max(5, int(w * 0.008))
    for y in range(h):
        dark = 0
        for x in range(0, w, 2):
            if pixels[x, y] < ink_threshold:
                dark += 1
                if dark >= min_dark:
                    break
        has_ink.append(dark >= min_dark)

    bands: list[tuple[int, int]] = []
    y = 0
    while y < h:
        if not has_ink[y]:
            y += 1
            continue
        start = y
        blank_run = 0
        while y < h:
            if has_ink[y]:
                blank_run = 0
            else:
                blank_run += 1
                if blank_run >= min_gap_px:
                    break
            y += 1
        end = min(h, y - blank_run + 1)
        if end - start >= min_strip_height:
            pad_top = max(0, start - 16)
            pad_bot = min(h, end + 16)
            bands.append((pad_top, pad_bot))

    strips = []
    for idx, (top, bot) in enumerate(bands, start=1):
        strip = img.crop((0, top, w, bot))
        dest = out / f"{src.stem}-sys-{idx:02d}.png"
        strip.save(dest)
        strips.append(dest)
    return strips
