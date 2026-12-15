#!/usr/bin/env python3
"""Combine the three selected F16 polar RCS figures into one panel."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def serif_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        "/System/Library/Fonts/Times.ttc",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def annotation_serif_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    stix = Path("/System/Library/Fonts/Supplemental/STIXGeneral.otf")
    return ImageFont.truetype(stix, size=size) if stix.exists() else serif_font(size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kappa-1p73913", type=Path, required=True)
    parser.add_argument("--kappa-2p66667", type=Path, required=True)
    parser.add_argument("--kappa-4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inputs = [args.kappa_1p73913, args.kappa_2p66667, args.kappa_4]
    labels = ["κL = 21.4", "κL = 32.8", "κL = 49.2"]
    delta_values = [
        [(13.12, 0.45), (12.17, 0.40), (16.56, 3.25)],
        [(16.24, 3.89), (32.21, 12.17), (18.97, 10.39)],
        [(22.55, 27.91), (19.20, 40.07), (34.42, 39.10)],
    ]
    images = [Image.open(path).convert("RGB") for path in inputs]

    # Replace the embedded coloured annotations with centered black text in a
    # clean band below each polar axis. This keeps the annotations separate
    # from the 180-degree tick and makes them legible in print.
    annotation_font = annotation_serif_font(52)
    exponent_font = annotation_serif_font(36)
    panel_centres = [images[0].width * fraction for fraction in (1 / 6, 1 / 2, 5 / 6)]
    for image, regime_values in zip(images, delta_values):
        image_draw = ImageDraw.Draw(image)
        image_draw.rectangle((0, 1680, image.width, image.height), fill="white")
        for centre, (delta_1e2, delta_1e4) in zip(panel_centres, regime_values):
            lines = (
                ("max|Δ|: 10", "-2", f"  {delta_1e2:.2f} dB"),
                ("max|Δ|: 10", "-4", f"  {delta_1e4:.2f} dB"),
            )
            for line_index, (prefix, exponent, suffix) in enumerate(lines):
                prefix_box = image_draw.textbbox((0, 0), prefix, font=annotation_font)
                exponent_box = image_draw.textbbox((0, 0), exponent, font=exponent_font)
                suffix_box = image_draw.textbbox((0, 0), suffix, font=annotation_font)
                prefix_width = prefix_box[2] - prefix_box[0]
                exponent_width = exponent_box[2] - exponent_box[0]
                suffix_width = suffix_box[2] - suffix_box[0]
                x = centre - (prefix_width + exponent_width + suffix_width) / 2
                baseline_y = 1715 + 72 * line_index
                image_draw.text((x, baseline_y), prefix, fill="#202020", font=annotation_font)
                x += prefix_width
                image_draw.text((x, baseline_y - 14), exponent, fill="#202020", font=exponent_font)
                x += exponent_width
                image_draw.text((x, baseline_y), suffix, fill="#202020", font=annotation_font)

    # Retain the shared legend only in the first row. The crop removes the
    # repeated legends but keeps the source headings in rows two and three.
    legend_crop = 150
    rows = [images[0], images[1].crop((0, legend_crop, images[1].width, images[1].height)),
            images[2].crop((0, legend_crop, images[2].width, images[2].height))]
    left_margin = 250
    width = left_margin + max(row.width for row in rows)
    height = sum(row.height for row in rows)
    combined = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(combined)
    font = serif_font(62)

    y = 0
    for row, label in zip(rows, labels):
        combined.paste(row, (left_margin, y))
        box = draw.textbbox((0, 0), label, font=font)
        text_image = Image.new("RGBA", (box[2] - box[0] + 30, box[3] - box[1] + 30), (255, 255, 255, 0))
        text_draw = ImageDraw.Draw(text_image)
        text_draw.text((15 - box[0], 15 - box[1]), label, fill="#202020", font=font)
        rotated = text_image.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
        x_pos = (left_margin - rotated.width) // 2
        y_pos = y + (row.height - rotated.height) // 2
        combined.paste(rotated, (x_pos, y_pos), rotated)
        y += row.height

    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.save(args.output, dpi=(600, 600), optimize=True)


if __name__ == "__main__":
    main()
