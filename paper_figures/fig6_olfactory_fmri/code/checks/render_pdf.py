import sys, fitz
src, out, zoom = sys.argv[1], sys.argv[2], float(sys.argv[3])
doc = fitz.open(src)
print("pages", doc.page_count)
for i, p in enumerate(doc):
    print(f"--- page {i+1} size {p.rect} ---")
    print(p.get_text()[:4000])
    p.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(f"{out}_p{i+1}.png")
