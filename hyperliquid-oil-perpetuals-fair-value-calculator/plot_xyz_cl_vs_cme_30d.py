#!/usr/bin/env python3
"""Quick 30-day comparison chart: Hyperliquid xyz:CL perp vs CME CL=F."""

from __future__ import annotations

import argparse
import csv
import json
import requests
from datetime import datetime, timezone, timedelta, date
from typing import Dict, List, Tuple


def fetch_hyperliquid_1d_closes(days: int = 30) -> List[Tuple[date, float]]:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": "xyz:CL",
            "interval": "1d",
            "startTime": start_ms,
            "endTime": end_ms,
        },
    }
    resp = requests.post("https://api.hyperliquid.xyz/info", json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    rows: Dict[date, float] = {}
    for item in data:
        ts_ms = int(item.get("t") or item.get("T") or item.get("time") or 0)
        close_px = item.get("c") or item.get("close")
        if ts_ms and close_px is not None:
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).date()
            rows[dt] = float(close_px)
    return sorted(rows.items(), key=lambda x: x[0])


def fetch_cme_clf_1d_closes() -> List[Tuple[date, float]]:
    url = "https://query1.finance.yahoo.com/v8/finance/chart/CL=F?range=1mo&interval=1d"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    result = payload["chart"]["result"][0]

    rows: Dict[date, float] = {}
    timestamps = result.get("timestamp", [])
    closes = result["indicators"]["quote"][0].get("close", [])
    for ts, close_px in zip(timestamps, closes):
        if close_px is None:
            continue
        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).date()
        rows[dt] = float(close_px)
    return sorted(rows.items(), key=lambda x: x[0])


def write_csv(path: str, merged: List[Tuple[date, float, float]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "xyz_cl_perp_close", "cme_cl_f_close"])
        for d, hl, cme in merged:
            writer.writerow([d.isoformat(), f"{hl:.6f}", f"{cme:.6f}"])


def _line_path(points: List[Tuple[float, float]]) -> str:
    return " ".join(
        [f"M {points[0][0]:.2f},{points[0][1]:.2f}"]
        + [f"L {x:.2f},{y:.2f}" for x, y in points[1:]]
    )


def write_svg(path: str, merged: List[Tuple[date, float, float]]) -> None:
    if len(merged) < 2:
        raise ValueError("Need at least 2 points to draw chart.")

    width, height = 1200, 650
    left, right, top, bottom = 80, 30, 50, 70
    plot_w = width - left - right
    plot_h = height - top - bottom

    xs = [i for i in range(len(merged))]
    y1 = [row[1] for row in merged]
    y2 = [row[2] for row in merged]
    y_min = min(y1 + y2)
    y_max = max(y1 + y2)
    y_pad = (y_max - y_min) * 0.08 if y_max > y_min else 1.0
    y_min -= y_pad
    y_max += y_pad

    def to_x(idx: int) -> float:
        return left + (idx / (len(merged) - 1)) * plot_w

    def to_y(v: float) -> float:
        return top + (y_max - v) / (y_max - y_min) * plot_h

    p1 = [(to_x(i), to_y(v)) for i, v in enumerate(y1)]
    p2 = [(to_x(i), to_y(v)) for i, v in enumerate(y2)]

    y_ticks = 6
    x_ticks = min(6, len(merged))

    lines = []
    labels = []
    for i in range(y_ticks + 1):
        yv = y_min + i * (y_max - y_min) / y_ticks
        yp = to_y(yv)
        lines.append(f'<line x1="{left}" y1="{yp:.2f}" x2="{width-right}" y2="{yp:.2f}" stroke="#e5e7eb" stroke-width="1"/>')
        labels.append(f'<text x="{left-10}" y="{yp+4:.2f}" text-anchor="end" font-size="12" fill="#374151">{yv:.2f}</text>')

    for i in range(x_ticks):
        idx = round(i * (len(merged) - 1) / max(1, x_ticks - 1))
        xp = to_x(idx)
        d = merged[idx][0].isoformat()
        lines.append(f'<line x1="{xp:.2f}" y1="{top}" x2="{xp:.2f}" y2="{height-bottom}" stroke="#f3f4f6" stroke-width="1"/>')
        labels.append(f'<text x="{xp:.2f}" y="{height-bottom+22}" text-anchor="middle" font-size="12" fill="#374151">{d}</text>')

    path1 = _line_path(p1)
    path2 = _line_path(p2)
    start_d, end_d = merged[0][0].isoformat(), merged[-1][0].isoformat()

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
<text x="{left}" y="28" font-size="20" font-family="Arial, sans-serif" fill="#111827">Last 30 Days: Hyperliquid xyz:CL vs CME WTI (CL=F)</text>
<text x="{left}" y="46" font-size="12" font-family="Arial, sans-serif" fill="#4b5563">{start_d} to {end_d}</text>
{''.join(lines)}
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#9ca3af" stroke-width="1.5"/>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#9ca3af" stroke-width="1.5"/>
<path d="{path1}" fill="none" stroke="#1d4ed8" stroke-width="2.5"/>
<path d="{path2}" fill="none" stroke="#dc2626" stroke-width="2.5"/>
{''.join(labels)}
<rect x="{left}" y="{height-38}" width="12" height="12" fill="#1d4ed8"/>
<text x="{left+18}" y="{height-28}" font-size="13" fill="#1f2937" font-family="Arial, sans-serif">Hyperliquid xyz:CL perp</text>
<rect x="{left+260}" y="{height-38}" width="12" height="12" fill="#dc2626"/>
<text x="{left+278}" y="{height-28}" font-size="13" fill="#1f2937" font-family="Arial, sans-serif">CME WTI via Yahoo CL=F</text>
</svg>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot xyz:CL vs CME CL=F over last 30 days.")
    parser.add_argument("--csv", default="xyz_cl_vs_cme_last30d.csv", help="Output CSV path")
    parser.add_argument("--svg", default="xyz_cl_vs_cme_last30d.svg", help="Output SVG path")
    args = parser.parse_args()

    hl = fetch_hyperliquid_1d_closes(days=30)
    cme = fetch_cme_clf_1d_closes()
    hl_map = {d: p for d, p in hl}
    cme_map = {d: p for d, p in cme}
    common = sorted(set(hl_map).intersection(cme_map))
    merged = [(d, hl_map[d], cme_map[d]) for d in common]
    if not merged:
        raise RuntimeError("No overlapping dates between Hyperliquid and CME datasets.")

    write_csv(args.csv, merged)
    write_svg(args.svg, merged)
    print(f"Saved {args.csv}")
    print(f"Saved {args.svg}")
    print(f"Rows: {len(merged)} | Start: {merged[0][0]} | End: {merged[-1][0]}")


if __name__ == "__main__":
    main()
