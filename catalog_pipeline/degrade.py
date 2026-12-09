"""Build page-aligned test PDFs for untagged-text and OCR benchmarks."""

import argparse
import io
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib

import pikepdf
import pymupdf


VARIANTS = ("untagged", "scan-clean", "scan-bad")
CATALOG_TAG_KEYS = ("/StructTreeRoot", "/MarkInfo", "/Outlines", "/PageLabels")
MARK_OPERATORS = {pikepdf.Operator(op) for op in ("BMC", "BDC", "EMC", "MP", "DP")}
MARK_FILTER = "BMC BDC EMC MP DP"


def _progress(variant, action, index, total):
    if index % 250 == 0 or index == total:
        print(f"{variant}: {action} {index}/{total} physical pages", flush=True)


def _content_substreams(pdf):
    """Form/appearance, tiling pattern, and Type 3 glyph content (not images)."""
    for obj in pdf.objects:
        if isinstance(obj, pikepdf.Stream) and (
            obj.get("/Subtype") == pikepdf.Name.Form or obj.get("/PatternType") == 1
        ):
            yield obj
        elif isinstance(obj, pikepdf.Dictionary) and obj.get("/Subtype") == pikepdf.Name.Type3:
            yield from obj.get("/CharProcs", {}).values()


def _without_marks(content):
    instructions = pikepdf.parse_content_stream(content)
    kept = [instruction for instruction in instructions if instruction.operator not in MARK_OPERATORS]
    if len(kept) != len(instructions):
        return pikepdf.unparse_content_stream(kept)


def _write_untagged(source, destination):
    with pikepdf.open(source) as pdf:
        for key in CATALOG_TAG_KEYS:
            if key in pdf.Root:
                del pdf.Root[key]
        if pdf.Root.get("/PageMode") == pikepdf.Name.UseOutlines:
            del pdf.Root["/PageMode"]
        for obj in pdf.objects:
            if isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
                for key in ("/StructParent", "/StructParents"):
                    if key in obj:
                        del obj[key]
        for index, page in enumerate(pdf.pages, 1):
            if page.get("/Tabs") == pikepdf.Name.S:
                del page.obj["/Tabs"]
            if page.get("/Contents") is not None:
                rewritten = _without_marks(page)
                if rewritten is not None:
                    page.Contents = pdf.make_stream(rewritten)
            _progress("untagged", "stripped", index, len(pdf.pages))
        for stream in _content_substreams(pdf):
            rewritten = _without_marks(stream)
            if rewritten is not None:
                stream.write(rewritten)
        pdf.save(destination, deterministic_id=True)


def _noisy_jpeg(pixmap, seed, page_index):
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(page_index,)))
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    image = image.rotate(
        rng.uniform(-1.5, 1.5), resample=Image.Resampling.BICUBIC, fillcolor=255
    )
    noise = rng.standard_normal((image.height, image.width), dtype=np.float32)
    noise *= 3.0  # standard deviation on a 0–255 scale
    noise += np.asarray(image)
    np.rint(noise, out=noise)
    np.clip(noise, 0, 255, out=noise)
    buffer = io.BytesIO()
    Image.fromarray(noise.astype(np.uint8)).save(buffer, format="JPEG", quality=60)
    return buffer.getvalue()


def _scan_settings(variant):
    if variant == "scan-clean":
        return 200, pymupdf.csRGB, pikepdf.Name.DeviceRGB, pikepdf.Name.FlateDecode
    return 150, pymupdf.csGRAY, pikepdf.Name.DeviceGray, pikepdf.Name.DCTDecode


def _write_scan(source, destination, variant, seed):
    dpi, colorspace, pdf_colorspace, pdf_filter = _scan_settings(variant)
    with pymupdf.open(source) as original, pikepdf.Pdf.new() as output:
        for index, page in enumerate(original):
            pixmap = page.get_pixmap(dpi=dpi, colorspace=colorspace, alpha=False)
            image_data = (
                zlib.compress(pixmap.samples_mv, level=1)
                if variant == "scan-clean" else _noisy_jpeg(pixmap, seed, index)
            )
            width, height = page.rect.width, page.rect.height
            out = output.add_blank_page(page_size=(width, height))
            img = output.make_stream(
                image_data, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                Width=pixmap.width, Height=pixmap.height, BitsPerComponent=8,
                ColorSpace=pdf_colorspace, Filter=pdf_filter,
            )
            out.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
            out.Contents = output.make_stream(
                f"q\n{width:.9f} 0 0 {height:.9f} 0 0 cm\n/Im0 Do\nQ\n".encode("ascii")
            )
            _progress(variant, "rendered", index + 1, len(original))
        output.save(destination, deterministic_id=True)


def verify(source, output, variant):
    """Check every physical page with pikepdf and PyMuPDF; fail at the first mismatch."""
    is_scan = variant != "untagged"
    with pikepdf.open(output) as pdf, pymupdf.open(output) as result, pymupdf.open(source) as original:
        def require(condition, message):
            if not condition:
                raise ValueError(f"{variant}: {message}")

        require(len(pdf.pages) == len(result) == len(original), "physical page count changed")
        for key in CATALOG_TAG_KEYS:
            require(key not in pdf.Root, f"pikepdf still sees {key}")
            require(result.xref_get_key(result.pdf_catalog(), key[1:])[0] == "null",
                    f"PyMuPDF still sees {key}")
        require(not result.get_toc() and not result.get_page_labels(), "PyMuPDF sees bookmarks or page labels")
        for obj in pdf.objects:
            if isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
                require("/StructParent" not in obj and "/StructParents" not in obj,
                        f"structure parent remains in object {obj.objgen}")
        if not is_scan:
            for stream in _content_substreams(pdf):
                require(not pikepdf.parse_content_stream(stream, MARK_FILTER),
                        f"marked content remains in stream {stream.objgen}")
        else:
            dpi, _, colorspace, compression = _scan_settings(variant)
        for index, (raw, page, src) in enumerate(zip(pdf.pages, result, original, strict=True), 1):
            where = f"physical page {index}"
            width, height = src.rect.width, src.rect.height
            require(abs(page.rect.width - width) < 0.01 and abs(page.rect.height - height) < 0.01,
                    f"{where}: displayed dimensions changed")
            if is_scan:
                ops = pikepdf.parse_content_stream(raw)
                require([str(op.operator) for op in ops] == ["q", "cm", "Do", "Q"],
                        f"{where}: content is not exactly one image draw")
                matrix = [float(value) for value in ops[1].operands]
                require(len(matrix) == 6 and all(abs(a - b) < 0.01 for a, b in zip(
                    matrix, [width, 0, 0, height, 0, 0], strict=True
                )), f"{where}: image does not cover the page")
                images = raw.Resources.XObject
                require(set(raw.Resources.keys()) == {"/XObject"} and len(images) == 1
                        and "/Annots" not in raw, f"{where}: extra resources or annotations")
                img = images[str(ops[2].operands[0])]
                require(img.Subtype == pikepdf.Name.Image and img.ColorSpace == colorspace
                        and img.Filter == compression and img.BitsPerComponent == 8,
                        f"{where}: unexpected raster encoding")
                require(abs(img.Width - math.ceil(width * dpi / 72)) <= 1
                        and abs(img.Height - math.ceil(height * dpi / 72)) <= 1,
                        f"{where}: incorrect raster resolution")
                require(len(page.get_images()) == 1 and not page.get_text().strip(),
                        f"{where}: PyMuPDF did not see an image-only page")
            else:
                require(raw.get("/Contents") is None or not pikepdf.parse_content_stream(raw, MARK_FILTER),
                        f"{where}: marked content remains")
                require(page.get_text() == src.get_text(), f"{where}: extracted text changed")
            _progress(variant, "verified", index, len(result))


def _generate(source, output, variant, seed):
    if output.resolve() == source.resolve():
        raise ValueError(f"refusing to replace source PDF: {source}")
    with NamedTemporaryFile(dir=output.parent, suffix=".pdf.tmp", delete=False) as file:
        temp = Path(file.name)
    try:
        if variant == "untagged":
            _write_untagged(source, temp)
        else:
            _write_scan(source, temp, variant, seed)
        verify(source, temp, variant)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="scan-bad requires NumPy and Pillow; no inference is used."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/degraded"))
    parser.add_argument("--variant", action="append", choices=VARIANTS,
                        help="repeat to select variants (default: all three)")
    parser.add_argument("--seed", type=int, default=0, help="scan-bad random seed (default: 0)")
    parser.add_argument("--verify-only", action="store_true", help="verify existing outputs, without rewriting")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not args.verify_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    for variant in args.variant or VARIANTS:
        output = args.out_dir / f"{variant}.pdf"
        print(f"{variant}: {'checking' if args.verify_only else 'building'} {output} (seed={args.seed})", flush=True)
        if args.verify_only:
            verify(args.source, output, variant)
        else:
            _generate(args.source, output, variant, args.seed)
        print(f"{variant}: verified {output} ({output.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
