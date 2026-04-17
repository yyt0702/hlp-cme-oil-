#!/usr/bin/env python3
"""Hourly comparison: Hyperliquid xyz:CL vs CME CL=F, with funding context."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple

import requests

UTC = timezone.utc


def floor_to_hour(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


def fetch_hyperliquid_hourly(days: int) -> Dict[datetime, float]:
    end_ms = int(datetime.now(UTC).timestamp() * 1000)
    start_ms = int((datetime.now(UTC) - timedelta(days=days)).timestamp() * 1000)
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": "xyz:CL",
            "interval": "1h",
            "startTime": start_ms,
            "endTime": end_ms,
        },
    }
    resp = requests.post("https://api.hyperliquid.xyz/info", json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    out: Dict[datetime, float] = {}
    for item in data:
        t_ms = int(item.get("t", 0))
        close_px = float(item.get("c", 0))
        if t_ms > 0:
            out[datetime.fromtimestamp(t_ms / 1000, tz=UTC)] = close_px
    return out


def fetch_hyperliquid_funding(days: int) -> Dict[datetime, float]:
    end_ms = int(datetime.now(UTC).timestamp() * 1000)
    start_ms = int((datetime.now(UTC) - timedelta(days=days)).timestamp() * 1000)
    payload = {
        "type": "fundingHistory",
        "coin": "xyz:CL",
        "startTime": start_ms,
        "endTime": end_ms,
    }
    resp = requests.post("https://api.hyperliquid.xyz/info", json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    out: Dict[datetime, float] = {}
    for item in data:
        t_ms = int(item.get("time", 0))
        rate = float(item.get("fundingRate", 0))
        if t_ms > 0:
            out[floor_to_hour(datetime.fromtimestamp(t_ms / 1000, tz=UTC))] = rate
    return out


def fetch_cme_hourly() -> Dict[datetime, float]:
    url = "https://query1.finance.yahoo.com/v8/finance/chart/CL=F?range=1mo&interval=1h"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    resp.raise_for_status()
    payload = resp.json()
    result = payload["chart"]["result"][0]
    ts = result.get("timestamp", [])
    closes = result["indicators"]["quote"][0].get("close", [])
    out: Dict[datetime, float] = {}
    for epoch_s, close_px in zip(ts, closes):
        if close_px is None:
            continue
        dt = floor_to_hour(datetime.fromtimestamp(int(epoch_s), tz=UTC))
        out[dt] = float(close_px)
    return out


def write_csv(path: str, rows: List[Tuple[datetime, float, float, float]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_utc", "xyz_cl_perp_close", "cme_cl_f_close", "hl_funding_rate_hourly"])
        for dt, hl, cme, fr in rows:
            w.writerow([dt.isoformat(), f"{hl:.6f}", f"{cme:.6f}", f"{fr:.10f}"])


def _path(points: List[Tuple[float, float]]) -> str:
    if not points:
        return ""
    return " ".join([f"M {points[0][0]:.2f},{points[0][1]:.2f}"] + [f"L {x:.2f},{y:.2f}" for x, y in points[1:]])


def _scale(vals: List[float], padding_frac: float = 0.08) -> Tuple[float, float]:
    vmin = min(vals)
    vmax = max(vals)
    if vmax == vmin:
        return vmin - 1.0, vmax + 1.0
    pad = (vmax - vmin) * padding_frac
    return vmin - pad, vmax + pad


def write_svg(path: str, rows: List[Tuple[datetime, float, float, float]]) -> None:
    if len(rows) < 2:
        raise ValueError("Need at least 2 overlapping hourly points.")

    width, height = 1400, 860
    left, right, top, bottom = 90, 40, 60, 70
    gap = 34
    top_h = 510
    bot_h = height - top - bottom - gap - top_h
    top_y0 = top
    top_y1 = top + top_h
    bot_y0 = top_y1 + gap
    bot_y1 = bot_y0 + bot_h
    plot_w = width - left - right

    xs = list(range(len(rows)))
    hl = [r[1] for r in rows]
    cme = [r[2] for r in rows]
    fr = [r[3] for r in rows]

    pmin, pmax = _scale(hl + cme, 0.08)
    fmax_abs = max(abs(min(fr)), abs(max(fr)), 1e-8)
    fmin, fmax = -fmax_abs * 1.1, fmax_abs * 1.1

    def to_x(i: int) -> float:
        return left + (i / (len(rows) - 1)) * plot_w

    def to_yp(v: float) -> float:
        return top_y0 + (pmax - v) / (pmax - pmin) * top_h

    def to_yf(v: float) -> float:
        return bot_y0 + (fmax - v) / (fmax - fmin) * bot_h

    p_hl = [(to_x(i), to_yp(v)) for i, v in enumerate(hl)]
    p_cme = [(to_x(i), to_yp(v)) for i, v in enumerate(cme)]

    y_grid = []
    labels = []

    for i in range(7):
        val = pmin + i * (pmax - pmin) / 6
        y = to_yp(val)
        y_grid.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>')
        labels.append(f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-size="12" fill="#374151">{val:.2f}</text>')

    for i in range(5):
        val = fmin + i * (fmax - fmin) / 4
        y = to_yf(val)
        y_grid.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#f3f4f6" stroke-width="1"/>')
        labels.append(f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-size="12" fill="#374151">{val*100:.3f}%</text>')

    x_tick_count = 10
    for i in range(x_tick_count):
        idx = round(i * (len(rows) - 1) / (x_tick_count - 1))
        x = to_x(idx)
        ts = rows[idx][0].strftime("%m-%d %H:%M")
        y_grid.append(f'<line x1="{x:.2f}" y1="{top_y0}" x2="{x:.2f}" y2="{bot_y1}" stroke="#f3f4f6" stroke-width="1"/>')
        labels.append(f'<text x="{x:.2f}" y="{height-bottom+24}" text-anchor="middle" font-size="11" fill="#4b5563">{ts}</text>')

    # Funding settlement markers (hourly). Only draw when non-zero funding record exists.
    markers = []
    for i, (_, _, _, rate) in enumerate(rows):
        if abs(rate) < 1e-12:
            continue
        x = to_x(i)
        color = "#16a34a" if rate >= 0 else "#dc2626"
        markers.append(f'<line x1="{x:.2f}" y1="{top_y0}" x2="{x:.2f}" y2="{top_y1}" stroke="{color}" stroke-width="0.6" opacity="0.12"/>')

    zero_y = to_yf(0.0)
    fr_bars = []
    bar_w = max(1.0, plot_w / len(rows) * 0.75)
    for i, v in enumerate(fr):
        x = to_x(i) - bar_w / 2
        y = to_yf(v)
        h = abs(y - zero_y)
        y_top = min(y, zero_y)
        color = "#16a34a" if v >= 0 else "#dc2626"
        fr_bars.append(f'<rect x="{x:.2f}" y="{y_top:.2f}" width="{bar_w:.2f}" height="{max(h,0.7):.2f}" fill="{color}" opacity="0.65"/>')

    title_start = rows[0][0].strftime("%Y-%m-%d %H:%M UTC")
    title_end = rows[-1][0].strftime("%Y-%m-%d %H:%M UTC")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
<text x="{left}" y="30" font-size="22" font-family="Arial, sans-serif" fill="#111827">Hourly: Hyperliquid xyz:CL vs CME WTI (CL=F) + Funding Settlements</text>
<text x="{left}" y="50" font-size="12" font-family="Arial, sans-serif" fill="#4b5563">{title_start} to {title_end}</text>
{''.join(y_grid)}
<line x1="{left}" y1="{top_y0}" x2="{left}" y2="{bot_y1}" stroke="#9ca3af" stroke-width="1.5"/>
<line x1="{left}" y1="{top_y1}" x2="{width-right}" y2="{top_y1}" stroke="#d1d5db" stroke-width="1.5"/>
<line x1="{left}" y1="{bot_y1}" x2="{width-right}" y2="{bot_y1}" stroke="#9ca3af" stroke-width="1.5"/>
{''.join(markers)}
<path d="{_path(p_hl)}" fill="none" stroke="#1d4ed8" stroke-width="2"/>
<path d="{_path(p_cme)}" fill="none" stroke="#f59e0b" stroke-width="2"/>
<line x1="{left}" y1="{zero_y:.2f}" x2="{width-right}" y2="{zero_y:.2f}" stroke="#6b7280" stroke-width="1"/>
{''.join(fr_bars)}
{''.join(labels)}
<rect x="{left}" y="{height-52}" width="12" height="12" fill="#1d4ed8"/><text x="{left+18}" y="{height-42}" font-size="13" fill="#1f2937">Hyperliquid xyz:CL perp (hourly close)</text>
<rect x="{left+345}" y="{height-52}" width="12" height="12" fill="#f59e0b"/><text x="{left+363}" y="{height-42}" font-size="13" fill="#1f2937">CME WTI via Yahoo CL=F (hourly close)</text>
<rect x="{left+725}" y="{height-52}" width="12" height="12" fill="#16a34a" opacity="0.65"/><text x="{left+743}" y="{height-42}" font-size="13" fill="#1f2937">Funding settlement rate (hourly, % panel)</text>
</svg>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot hourly xyz:CL vs CME + funding settlements.")
    parser.add_argument("--days", type=int, default=30, help="Lookback window in days")
    parser.add_argument("--csv", default="xyz_cl_vs_cme_hourly_funding.csv", help="Output CSV path")
    parser.add_argument("--svg", default="xyz_cl_vs_cme_hourly_funding.svg", help="Output SVG path")
    args = parser.parse_args()

    hl = fetch_hyperliquid_hourly(args.days)
    cme = fetch_cme_hourly()
    funding = fetch_hyperliquid_funding(args.days)

    common = sorted(set(hl.keys()).intersection(cme.keys()))
    rows: List[Tuple[datetime, float, float, float]] = []
    for ts in common:
        rows.append((ts, hl[ts], cme[ts], funding.get(ts, 0.0)))

    if not rows:
        raise RuntimeError("No overlapping hourly timestamps between Hyperliquid and CME series.")

    write_csv(args.csv, rows)
    write_svg(args.svg, rows)
    print(f"Saved {args.csv}")
    print(f"Saved {args.svg}")
    print(f"Rows: {len(rows)} | Start: {rows[0][0].isoformat()} | End: {rows[-1][0].isoformat()}")


if __name__ == "__main__":
    main()
