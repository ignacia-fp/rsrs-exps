"""Render dependency-free SVG/PNG summaries for the stored 10,201-DOF run."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


ROOT = Path("results/level-budget-10201-corrected")
OUT = ROOT / "corrected_plots"


def esc(value: object) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def line_chart(path: Path, series: dict[str, list[float]], labels: list[str], title: str, ylabel: str) -> None:
    width, height = 1000, 600
    left, right, top, bottom = 100, 40, 70, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max(max(values, default=0.0) for values in series.values()) or 1.0
    maximum *= 1.12
    colors = {"factor storage": "#222", "sample workspace": "#666", "available cache": "#999", "sample cache": "#444", "checkpoints": "#777", "total": "#aaa"}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    svg += ['<rect width="100%" height="100%" fill="white"/>', '<g font-family="serif" fill="#111">']
    svg += [f'<text x="{width/2}" y="35" text-anchor="middle" font-size="24">{esc(title)}</text>']
    svg += [f'<text x="25" y="{height/2}" transform="rotate(-90 25 {height/2})" text-anchor="middle" font-size="18">{esc(ylabel)}</text>']
    for i in range(6):
        y = top + plot_h * i / 5
        value = maximum * (1 - i / 5)
        svg += [f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>', f'<text x="{left-10}" y="{y+5:.1f}" text-anchor="end" font-size="13">{value:.2f}</text>']
    for i, label in enumerate(labels):
        x = left + plot_w * i / max(1, len(labels)-1)
        svg += [f'<line x1="{x:.1f}" y1="{top+plot_h}" x2="{x:.1f}" y2="{top+plot_h+6}" stroke="#111"/>', f'<text x="{x:.1f}" y="{top+plot_h+28}" text-anchor="middle" font-size="14">{esc(label)}</text>']
    for name, values in series.items():
        points = []
        for i, value in enumerate(values):
            x = left + plot_w * i / max(1, len(labels)-1)
            y = top + plot_h * (1 - value / maximum)
            points.append(f"{x:.1f},{y:.1f}")
            svg += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="white" stroke="{colors.get(name, "#333")}" stroke-width="2"/>']
        svg += [f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors.get(name, "#333")}" stroke-width="3"/>']
    legend_x = left + 20
    for j, name in enumerate(series):
        x = legend_x + j * 190
        svg += [f'<line x1="{x}" y1="{height-35}" x2="{x+35}" y2="{height-35}" stroke="{colors.get(name, "#333")}" stroke-width="3"/>', f'<text x="{x+45}" y="{height-30}" font-size="14">{esc(name)}</text>']
    svg += ['</g></svg>']
    path.write_text("\n".join(svg) + "\n")
    try:
        subprocess.run(["convert", "-font", "DejaVu-Sans", str(path), str(path.with_suffix(".png"))], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pass


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reports = {mode: json.loads((ROOT / mode / "plots" / "timing_report_corrected.json").read_text()) for mode in ("full", "level")}
    labels = ["level 4", "level 3", "level 2"]
    line_chart(OUT / "memory_components.svg", {"factor storage": [r["factor_memory_bytes"] / 2**30 for r in reports["full"]["checkpoint_memory"]], "sample workspace": [r["sample_cache_memory_bytes"] / 2**30 for r in reports["full"]["checkpoint_memory"]], "available cache": [r["sample_cache_available_bytes"] / 2**30 for r in reports["full"]["levels"]]}, labels, "10,201-DOF full-cache memory and availability", "GiB")
    line_chart(OUT / "memory_components_level_budget.svg", {"factor storage": [r["factor_memory_bytes"] / 2**30 for r in reports["level"]["checkpoint_memory"]], "sample workspace": [r["sample_cache_memory_bytes"] / 2**30 for r in reports["level"]["checkpoint_memory"]], "available cache": [r["sample_cache_available_bytes"] / 2**30 for r in reports["level"]["levels"]]}, labels, "10,201-DOF level-budget memory and availability", "GiB")
    for mode, report in reports.items():
        disk = report["disk_artifacts"]
        line_chart(
            OUT / f"disk_components_{mode}.svg",
            {
                "sample cache": [disk["raw_sample_cache"]["bytes"] / 2**30] * len(labels),
                "checkpoints": [disk["checkpoint_bytes"] / 2**30] * len(labels),
                "total": [disk["total_bytes"] / 2**30] * len(labels),
            },
            labels,
            f"10,201-DOF {mode} disk footprint",
            "GiB",
        )
    for mode, report in reports.items():
        levels = report["levels"]
        path = OUT / f"level_timings_{mode}.svg"
        width, height = 1000, 560
        values = [x["seconds"] for x in levels]
        maximum = max(values, default=1.0) * 1.25
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="white"/><g font-family="serif" fill="#111">', f'<text x="500" y="35" text-anchor="middle" font-size="24">10,201-DOF {mode} factorization by level</text>']
        for i, item in enumerate(levels):
            x = 130 + i * 250
            h = 380 * item["seconds"] / maximum
            y = 460 - h
            svg += [f'<rect x="{x}" y="{y:.1f}" width="130" height="{h:.1f}" fill="#555"/>', f'<text x="{x+65}" y="{y-12:.1f}" text-anchor="middle" font-size="14">{item["seconds"]:.2f}s</text>', f'<text x="{x+65}" y="490" text-anchor="middle" font-size="14">level {item["level"]}</text>', f'<text x="{x+65}" y="515" text-anchor="middle" font-size="12">boxes={item["boxes"]}, samples={item["samples_used"]}</text>', f'<text x="{x+65}" y="535" text-anchor="middle" font-size="12">active={item["active_dofs_after"]}</text>']
        svg += ['</g></svg>']
        path.write_text("\n".join(svg) + "\n")
        try:
            subprocess.run(["convert", "-font", "DejaVu-Sans", str(path), str(path.with_suffix(".png"))], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            pass


if __name__ == "__main__":
    main()
