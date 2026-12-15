#!/usr/bin/env python3
"""Assemble six ParaView field renders into the paper layout."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "corrected_f16_fields" / "paraview_relief"
OUTPUT = ROOT / "latex" / "f16_total_field_k49p2_paraview"
FONT = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf"


def main() -> None:
    tile = 1000
    left = 120
    top = 92
    gap = 22
    bar_gap = 38
    bar_height = 44
    tick_height = 82
    # Leave room for the tick labels and the color-bar title.  The previous
    # canvas ended inside the title's glyph box, which clipped its lower edge.
    bottom = bar_gap + bar_height + tick_height + 48
    canvas = Image.new("RGB", (left + 3 * tile + 2 * gap, top + 2 * tile + gap + bottom), "white")
    title_font = ImageFont.truetype(BOLD, 56)
    row_font = ImageFont.truetype(BOLD, 50)
    draw = ImageDraw.Draw(canvas)

    for column, source in enumerate(range(1, 4)):
        x = left + column * (tile + gap)
        label = f"Source {source}"
        box = draw.textbbox((0, 0), label, font=title_font)
        draw.text((x + (tile - (box[2] - box[0])) / 2, 20), label, fill="black", font=title_font)
        for row, plane in enumerate(("xy", "xz")):
            image = Image.open(INPUT / f"{plane}_source_{source}_relief.png").convert("RGB")
            image = image.resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(image, (x, top + row * (tile + gap)))

    for row, label in enumerate(("XY plane", "XZ plane")):
        box = draw.textbbox((0, 0), label, font=row_font)
        label_image = Image.new("RGBA", (box[2] - box[0] + 20, box[3] - box[1] + 20), (255, 255, 255, 0))
        label_draw = ImageDraw.Draw(label_image)
        label_draw.text((10, 5), label, fill="black", font=row_font)
        label_image = label_image.rotate(90, expand=True)
        y = top + row * (tile + gap) + (tile - label_image.height) // 2
        canvas.paste(label_image, ((left - label_image.width) // 2, y), label_image)

    stops = (
        (0.00, (20, 31, 77)),
        (0.23, (27, 99, 156)),
        (0.38, (84, 182, 193)),
        (0.50, (241, 240, 187)),
        (0.62, (246, 176, 82)),
        (0.77, (227, 77, 46)),
        (1.00, (145, 8, 27)),
    )
    bar_x0 = left + 80
    bar_x1 = left + 3 * tile + 2 * gap - 80
    bar_y0 = top + 2 * tile + gap + bar_gap
    for x in range(bar_x0, bar_x1):
        t = (x - bar_x0) / max(1, bar_x1 - bar_x0 - 1)
        for (ta, ca), (tb, cb) in zip(stops[:-1], stops[1:]):
            if ta <= t <= tb:
                u = (t - ta) / (tb - ta)
                colour = tuple(round((1 - u) * a + u * b) for a, b in zip(ca, cb))
                break
        draw.line((x, bar_y0, x, bar_y0 + bar_height), fill=colour)
    draw.rectangle((bar_x0, bar_y0, bar_x1, bar_y0 + bar_height), outline="black", width=3)
    tick_font = ImageFont.truetype(FONT, 42)
    for value in (0.35, 0.65, 1.00, 1.35, 1.65):
        t = (value - 0.35) / (1.65 - 0.35)
        x = round(bar_x0 + t * (bar_x1 - bar_x0))
        draw.line((x, bar_y0 + bar_height, x, bar_y0 + bar_height + 12), fill="black", width=3)
        label = f"{value:.2f}" if value != 1.0 else "1.00"
        box = draw.textbbox((0, 0), label, font=tick_font)
        draw.text((x - (box[2] - box[0]) / 2, bar_y0 + bar_height + 14), label, fill="black", font=tick_font)
    bar_label = "Total field magnitude |u|"
    box = draw.textbbox((0, 0), bar_label, font=tick_font)
    draw.text(((canvas.width - (box[2] - box[0])) / 2, bar_y0 + bar_height + 51), bar_label, fill="black", font=tick_font)

    canvas.save(OUTPUT.with_suffix(".png"), dpi=(300, 300))
    canvas.save(OUTPUT.with_suffix(".pdf"), resolution=300.0)
    print(OUTPUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
