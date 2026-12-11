import sys, re, fitz
pdf, svg, out = sys.argv[1], sys.argv[2], sys.argv[3]
doc = fitz.open(pdf); p = doc[0]
print("pdf pages", doc.page_count, "size (in)", round(p.rect.width/72,3), round(p.rect.height/72,3))
print("fonts:", sorted({(f[3], f[1], f[2]) for f in p.get_fonts(full=True)}))
print("images:", len(p.get_images(full=True)), [ (i[2], i[3]) for i in p.get_images(full=True)][:9])
txt = p.get_text(); print("pdf text sample:", " | ".join(txt.split("\n")[:12]))
pm = p.get_pixmap(dpi=300); pm.save(out + "_pdf300.png")
# crop panel (a) region at print scale (300 dpi)
clip = fitz.Rect(0, 0.45*72, 7.16*72, 1.55*72)
p.get_pixmap(dpi=300, clip=clip).save(out + "_pdf300_panel_a.png")
s = open(svg, encoding="utf-8").read()
print("svg <text> elements:", len(re.findall(r"<text", s)), " <image>:", len(re.findall(r"<image", s)), " gids:", sorted(set(re.findall(r'id="(panel_[a-z_]+)"', s))))
