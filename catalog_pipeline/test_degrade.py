import pikepdf
import pymupdf
import pytest

from catalog_pipeline.degrade import VARIANTS, main


@pytest.fixture
def tagged_pdf(tmp_path):
    base, tagged = (tmp_path / name for name in ("base.pdf", "tagged.pdf"))
    with pymupdf.open() as doc:
        for index, rotation in enumerate((0, 90), 1):
            page = doc.new_page(width=120, height=160)
            page.insert_text((20, 40), f"Physical page {index}")
            page.set_rotation(rotation)
        doc.set_toc([[1, "First", 1], [1, "Second", 2]])
        doc.set_page_labels([{"startpage": 0, "prefix": "custom-", "style": "D"}])
        doc.save(base)
    with pikepdf.open(base) as pdf:
        pdf.Root.MarkInfo = pikepdf.Dictionary(Marked=True)
        pdf.Root.StructTreeRoot = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.StructTreeRoot))
        for i, page in enumerate(pdf.pages):
            page.StructParents = i
            stream = pdf.make_stream(b"/Artifact BMC\n0 0 10 10 re f\nEMC\n")
            stream.Type, stream.Subtype = pikepdf.Name.XObject, pikepdf.Name.Form
            stream.BBox = pikepdf.Array([0, 0, 10, 10])
            page.Resources.XObject = pikepdf.Dictionary(Fm0=stream)
            page.Contents = pikepdf.Array([
                pdf.make_stream(b"/P <</MCID 0>> BDC\n"),
                *page.Contents,
                pdf.make_stream(b"EMC\n/Artifact MP\n/Fm0 Do\n"),
            ])
        pdf.save(tagged)
    return tagged


def test_degradation_is_repeatable_and_page_aligned(tagged_pdf, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        main([str(tagged_pdf), "--out-dir", str(output), "--seed", "7"])
    for variant in VARIANTS:
        filename = f"{variant}.pdf"
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
    main([str(tagged_pdf), "--out-dir", str(first), "--verify-only"])

    with pymupdf.open(first / "untagged.pdf") as pdf:
        assert [page.get_text().strip() for page in pdf] == ["Physical page 1", "Physical page 2"]
        assert [page.rotation for page in pdf] == [0, 90]
    with pymupdf.open(tagged_pdf) as source, pikepdf.open(first / "scan-clean.pdf") as clean:
        for src, page in zip(source, clean.pages, strict=True):
            raster = src.get_pixmap(dpi=200, colorspace=pymupdf.csRGB, alpha=False)
            assert page.Resources.XObject.Im0.read_bytes() == raster.samples

    main([str(tagged_pdf), "--out-dir", str(second), "--seed", "8", "--variant", "scan-bad"])
    assert (first / "scan-bad.pdf").read_bytes() != (second / "scan-bad.pdf").read_bytes()
