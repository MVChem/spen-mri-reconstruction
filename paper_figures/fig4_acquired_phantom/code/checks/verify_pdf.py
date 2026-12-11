"""Check that the PDF holds every tile as an exact integer pixel replication of its source array.

  python verify_pdf.py <figure.pdf> <figure4_data.npz> <figure.json>

Extracts the embedded images (PyMuPDF), orders them by position, and compares each with the
8-bit [0, 1]-windowed source array (full view) or its field-of-view crop (enlarged region).
"""
import json
import sys

import numpy as np
import pymupdf

pdf, data, rec = sys.argv[1:4]
record = json.loads(open(rec).read())
z = np.load(data, allow_pickle=False)
cases = list(record["enlarged_region"]["upper_left_xy_zero_based"].items())
methods = record["methods"]
roi, grid = record["enlarged_region"]["size_spen_pixels"], record["spen_grid"]

doc = pymupdf.open(pdf)
page = doc[0]
imgs = []
for inf in page.get_image_info(xrefs=True):
    pix = pymupdf.Pixmap(doc, inf["xref"])
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if inf["transform"][3] < 0:                      # stored bottom-up, flipped by the placement matrix
        a = a[::-1]
    imgs.append((inf["bbox"], a, pix.colorspace.name if pix.colorspace else "?"))
imgs.sort(key=lambda t: (round(t[0][1]), round(t[0][0])))
assert len(imgs) == 2 * len(cases) * len(methods), len(imgs)

worst = 0
for i, (bbox, a, cs) in enumerate(imgs):
    r, j = divmod(i, 2 * len(cases))
    c, is_zoom = divmod(j, 2)
    name, (x0, y0) = cases[c]
    src = z[f"case{c:02d}_{methods[r]}"]
    u8 = np.rint(np.clip(src.astype(np.float64), 0, 1) * 255).astype(np.uint8)
    assert a.shape[2] == 1 or (a[..., 0] == a[..., 1]).all(), "tile is not gray"
    g = a[..., 0]
    n = src.shape[0]
    if not is_zoom:
        k = g.shape[0] // n
        want = np.repeat(np.repeat(u8, k, 0), k, 1)
    else:
        per = g.shape[0] // roi                      # stored samples per SPEN pixel
        k = per * grid // n
        up = np.repeat(np.repeat(u8, k, 0), k, 1)
        want = up[y0 * per:(y0 + roi) * per, x0 * per:(x0 + roi) * per]
    ok = g.shape == want.shape and np.array_equal(g, want)
    worst += not ok
    w_in = (bbox[2] - bbox[0]) / 72
    print(f"{methods[r]:10s} {name:12s} {'enlarged' if is_zoom else 'full':8s} {str(g.shape):11s} "
          f"x{k:<2d} {cs:10s} {w_in:.3f} in  {'exact' if ok else 'MISMATCH'}")
print("fonts:", sorted({f[3] for f in page.get_fonts()}))
print("page (in):", round(page.rect.width / 72, 4), "x", round(page.rect.height / 72, 4))
print("ALL TILES EXACT" if worst == 0 else f"{worst} MISMATCHED TILES")
sys.exit(1 if worst else 0)
