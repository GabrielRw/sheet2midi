"""PDF page rendering and horizontal projection system strip cropping."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Union


def render_pdf_pages(
    pdf_path: Union[str, Path],
    out_dir: Union[str, Path],
    dpi: int = 300,
    pages: list[int] | None = None,
) -> list[Path]:
    """Render PDF pages to PNG files using pypdfium2 or pdftoppm."""
    src = Path(pdf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []

    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(str(src))
        scale = dpi / 72.0
        total = len(doc)
        target_pages = pages if pages else list(range(1, total + 1))
        for page_num in target_pages:
            if not (1 <= page_num <= total):
                continue
            page = doc[page_num - 1]
            bitmap = page.render(scale=scale)
            img = bitmap.to_pil()
            dest = out / f"page-{page_num:03d}.png"
            img.save(dest)
            rendered.append(dest)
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


def preprocess_scan_image(
    image_path: Union[str, Path],
    out_path: Union[str, Path],
    autocontrast_cutoff: int = 2,
) -> Path:
    """Enhance faint staff lines, beams, and dots on a scan PNG before OMR."""
    try:
        from PIL import Image, ImageFilter, ImageOps  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to preprocess scan images. Install with: uv pip install -e '.[pdf]'"
        ) from exc

    img = Image.open(image_path).convert("L")
    img = ImageOps.autocontrast(img, cutoff=max(0, min(10, int(autocontrast_cutoff))))
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=8))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    return dest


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
    w, h = img.size
    pixels = img.load()

    # Horizontal ink density projection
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

    # Group non empty horizontal bands separated by at least min_gap_px blank rows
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

    strips: list[Path] = []
    for idx, (top, bot) in enumerate(bands, start=1):
        strip = img.crop((0, top, w, bot))
        dest = out / f"{src.stem}-sys-{idx:02d}.png"
        strip.save(dest)
        strips.append(dest)
    return strips
