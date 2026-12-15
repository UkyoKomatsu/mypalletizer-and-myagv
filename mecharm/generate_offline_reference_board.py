"""Offline A4 ArUco board. No devices, captures, or robot dependencies."""
import argparse
import json
import math
from pathlib import Path

import cv2

DICT = "DICT_4X4_50"
CENTERS = ((-65,40),(65,40),(65,-40),(-65,-40))
EDGE = 24
A4 = (210,297)
PT_PER_MM = 72/25.4
RULER = 100


def board_model(measured_x_mm=RULER, measured_y_mm=RULER):
    """Scale design coordinates by measured printed ruler lengths; leave PDF nominal."""
    if not all(math.isfinite(v) and 90 <= v <= 110 for v in (measured_x_mm, measured_y_mm)):
        raise ValueError("Each 100 mm ruler measurement must be finite and 90..110 mm")
    sx, sy = measured_x_mm/RULER, measured_y_mm/RULER
    return {
        "dictionary": DICT,
        "units": "mm",
        "corner_order": ["top_left","top_right","bottom_right","bottom_left"],
        "axes": {"x":"right","y":"page_top","z":"up_from_page"},
        "origin": "center of the four marker centers, on printed plane",
        "nominal_marker_edge_mm": EDGE,
        "actual_marker_edge_xy_mm": [EDGE*sx, EDGE*sy],
        "ruler_nominal_mm": RULER,
        "ruler_measured_xy_mm": [measured_x_mm, measured_y_mm],
        "print_scale_xy": [sx,sy],
        "markers": [
            {"id": i, "corners_mm": [[(x+dx)*sx,(y+dy)*sy,0]
                    for dx,dy in [(-12,12),(12,12),(12,-12),(-12,-12)]]}
            for i,(x,y) in enumerate(CENTERS)
        ],
    }


def target_pdf():
    """Return one A4 PDF page containing only vector operations and ASCII text."""
    out = []
    def p(x,y): return ((x+A4[0]/2)*PT_PER_MM,(y+A4[1]/2)*PT_PER_MM)
    def line(x1,y1,x2,y2,w=.25):
        a,b=p(x1,y1); c,d=p(x2,y2)
        out.append(f"{w*PT_PER_MM:.4f} w {a:.5f} {b:.5f} m {c:.5f} {d:.5f} l S")
    def rect(x,y,w,h):
        a,b=p(x,y)
        out.append(f"{a:.5f} {b:.5f} {w*PT_PER_MM:.5f} {h*PT_PER_MM:.5f} re f")
    def label(x,y,s,pt=9):
        a,b=p(x,y)
        s=s.replace("(","\\(").replace(")","\\)")
        out.append(f"BT /F1 {pt} Tf {a:.5f} {b:.5f} Td ({s}) Tj ET")
    out.append("0 g 0 G")
    label(-77,128,"Fixed LEGO reference board | DICT_4X4_50",16)
    label(-77,116,"A4 portrait | Actual size / 100% | Turn off Fit to page",11)
    label(-77,108,"Measure both 100 mm rulers after printing. Tape page flat.",10)
    label(-77,100,"Keep marks free of labels, glare, fingers and LEGO.",10)
    cell=EDGE/6
    dictionary=cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco,DICT))
    for i,(x,y) in enumerate(CENTERS):
        bits=cv2.aruco.generateImageMarker(dictionary,i,6,borderBits=1)
        for r in range(6):
            for c in range(6):
                if not bits[r,c]:
                    rect(x-EDGE/2+c*cell,y+EDGE/2-(r+1)*cell,cell,cell)
        label(x-4, y+17 if y>0 else y-20, f"ID {i}",8)
    out.append("0.70 G")
    line(-45,0,45,0,.12); line(0,-20,0,24,.12)
    x,y=p(-40,-22)
    out.append(f"0.33 w [2 2] 0 d {x:.5f} {y:.5f} {80*PT_PER_MM:.5f} {44*PT_PER_MM:.5f} re S [] 0 d")
    out.append("0 G")
    label(2,24,"+Y",8); label(45,1,"+X",8)
    label(-39,-26,"Place LEGO here; 2x4 long side along +X",8)
    # Ruler calibration marks: measure tick center to tick center.
    line(-50,-100,50,-100,.2)
    line(90,-50,90,50,.2)
    for i in range(11):
        d=2.5 if i%5==0 else 1.3
        line(-50+10*i,-100-d,-50+10*i,-100+d,.17)
        line(90-d,-50+10*i,90+d,-50+10*i,.17)
    label(-50,-108,"0"); label(46,-108,"100")
    label(-20,-113,"X ruler (mm)")
    label(86,-57,"0"); label(85,56,"100")
    label(78,63,"Y mm",8)
    label(-77,-127,"Origin: central cross on page; +Z upward out of the page.",9)
    label(-77,-135,"If ruler differs from nominal, record actual X and Y in the model.",9)
    stream=("\n".join(out)+"\n").encode("ascii")
    w,h=(n*PT_PER_MM for n in A4)
    objs=[
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.6f} {h:.6f}] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".encode("ascii"),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")+stream+b"endstream",
    ]
    pdf=bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets=[0]
    for i,obj in enumerate(objs,1):
        offsets.append(len(pdf))
        pdf.extend(f"{i} 0 obj\n".encode()+obj+b"\nendobj\n")
    xref=len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    pdf.extend("".join(f"{o:010d} 00000 n \n" for o in offsets[1:]).encode())
    pdf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(pdf)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path, default=Path("offline_reference_board.pdf"))
    p.add_argument("--model", type=Path, default=Path("offline_reference_board.json"))
    p.add_argument("--measured-x-mm", type=float, default=RULER)
    p.add_argument("--measured-y-mm", type=float, default=RULER)
    p.add_argument("--model-only", action="store_true", help="recalibrate model without replacing PDF")
    args=p.parse_args()
    try:
        model=board_model(args.measured_x_mm,args.measured_y_mm)
    except ValueError as exc:
        p.error(str(exc))
    if not args.model_only and args.model.resolve() == args.pdf.resolve():
        p.error("PDF and model paths must be different")
    if not args.model_only:
        args.pdf.write_bytes(target_pdf())
    args.model.write_text(json.dumps(model,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
