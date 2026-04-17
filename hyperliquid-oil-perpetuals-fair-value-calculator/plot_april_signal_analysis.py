#!/usr/bin/env python3
"""Build April 2026 xyz:CL signal dataset and charts.

Outputs:
- CSV with aligned hourly HL + CME data and signal metrics
- Signal chart (mark/oracle/fair + edge/action)
- Key dashboard visualization
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import requests
import yfinance as yf

from fair_value_spline import FairValueSpline, MarketSample, RollConfig, TauEstimator

UTC = timezone.utc


@dataclass(frozen=True)
class FetchConfig:
    start: datetime
    end: datetime
    coin: str = "xyz:CL"
    interval: str = "1h"
    cme_front: str = "CLK26.NYM"
    cme_back: str = "CLM26.NYM"


def floor_hour(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert("UTC").floor("h") if ts.tzinfo else ts.tz_localize("UTC").floor("h")


def fetch_hl_candles(cfg: FetchConfig) -> pd.DataFrame:
    payload = {
        "type": "candleSnapshot",
        "req": {
            "coin": cfg.coin,
            "interval": cfg.interval,
            "startTime": int(cfg.start.timestamp() * 1000),
            "endTime": int(cfg.end.timestamp() * 1000),
        },
    }
    resp = requests.post("https://api.hyperliquid.xyz/info", json=payload, timeout=30)
    resp.raise_for_status()

    rows = []
    for item in resp.json():
        ts = pd.to_datetime(int(item["t"]), unit="ms", utc=True).floor("h")
        rows.append({
            "ts": ts,
            "hl_mark": float(item["c"]),
            "hl_open": float(item["o"]),
            "hl_high": float(item["h"]),
            "hl_low": float(item["l"]),
            "hl_volume": float(item["v"]),
        })
    df = pd.DataFrame(rows).drop_duplicates("ts", keep="last").sort_values("ts")
    return df


def fetch_hl_funding(cfg: FetchConfig) -> pd.DataFrame:
    payload = {
        "type": "fundingHistory",
        "coin": cfg.coin,
        "startTime": int(cfg.start.timestamp() * 1000),
        "endTime": int(cfg.end.timestamp() * 1000),
    }
    resp = requests.post("https://api.hyperliquid.xyz/info", json=payload, timeout=30)
    resp.raise_for_status()

    rows = []
    for item in resp.json():
        ts = pd.to_datetime(int(item["time"]), unit="ms", utc=True).floor("h")
        premium = float(item.get("premium", 0.0))
        mark = None
        if "markPx" in item:
            mark = float(item["markPx"])
        rows.append(
            {
                "ts": ts,
                "funding_rate": float(item["fundingRate"]),
                "hl_premium": premium,
                "hl_mark_from_funding": mark,
            }
        )

    df = pd.DataFrame(rows).drop_duplicates("ts", keep="last").sort_values("ts")
    return df


def fetch_cme_hourly(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    history = yf.Ticker(symbol).history(start=start, end=end, interval="1h", auto_adjust=False)
    if history.empty:
        raise RuntimeError(f"No CME hourly data returned for {symbol}")

    history = history.reset_index()
    time_col = "Datetime" if "Datetime" in history.columns else history.columns[0]
    history["ts"] = pd.to_datetime(history[time_col], utc=True).dt.floor("h")
    return history[["ts", "Close"]].rename(columns={"Close": symbol})


def build_dataset(cfg: FetchConfig, tau: float, threshold: float, fallback_baseline: float) -> pd.DataFrame:
    hl_candles = fetch_hl_candles(cfg)
    hl_funding = fetch_hl_funding(cfg)
    cme_front = fetch_cme_hourly(cfg.cme_front, cfg.start, cfg.end)
    cme_back = fetch_cme_hourly(cfg.cme_back, cfg.start, cfg.end)

    df = hl_candles.merge(hl_funding, on="ts", how="inner")
    df = df.merge(cme_front, on="ts", how="inner").merge(cme_back, on="ts", how="inner")
    df = df.sort_values("ts").reset_index(drop=True)

    # funding premium relation: premium = (mark - oracle) / oracle
    df["hl_oracle"] = df["hl_mark"] / (1.0 + df["hl_premium"])
    df["market_spread"] = df["hl_oracle"] - df["hl_mark"]
    df["calendar_spread"] = df[cfg.cme_front] - df[cfg.cme_back]

    spline = FairValueSpline(RollConfig(tau=tau, signal_threshold=threshold))
    tau_estimator = TauEstimator(spline, max_samples=72, min_samples=6, min_fit_span_hours=12.0)
    history: Deque[MarketSample] = deque(maxlen=200)

    baseline_values = []
    roll_values = []
    fair_spread_values = []
    fair_mark_values = []
    edge_values = []
    action_values = []
    strength_values = []
    front_weight_values = []

    for _, row in df.iterrows():
        ts = row["ts"].to_pydatetime().astimezone(UTC)
        front = float(row[cfg.cme_front])
        back = float(row[cfg.cme_back])
        observed_spread = float(row["market_spread"])

        history.append(MarketSample(timestamp=ts, front_price=front, back_price=back, observed_spread=observed_spread))
        estimated_baseline: Optional[float] = tau_estimator.estimate_baseline(list(history), tau)
        baseline = estimated_baseline if estimated_baseline is not None else fallback_baseline

        roll_spread = spline.compute_fair_spread_with_tau(front, back, ts, tau)
        fair_spread = baseline + roll_spread
        fair_mark = float(row["hl_oracle"]) - fair_spread
        edge = observed_spread - fair_spread

        if edge > threshold:
            action = "BUY"
            strength = min(1.0, edge / (3.0 * threshold))
        elif edge < -threshold:
            action = "SELL"
            strength = min(1.0, abs(edge) / (3.0 * threshold))
        else:
            action = "HOLD"
            strength = 0.0

        baseline_values.append(baseline)
        roll_values.append(roll_spread)
        fair_spread_values.append(fair_spread)
        fair_mark_values.append(fair_mark)
        edge_values.append(edge)
        action_values.append(action)
        strength_values.append(strength)
        front_weight_values.append(spline.current_front_weight(ts))

    df["baseline_spread"] = baseline_values
    df["roll_spread"] = roll_values
    df["fair_spread"] = fair_spread_values
    df["fair_mark"] = fair_mark_values
    df["edge"] = edge_values
    df["action"] = action_values
    df["signal_strength"] = strength_values
    df["front_weight"] = front_weight_values

    return df


def plot_signal_chart(df: pd.DataFrame, out_path: Path, threshold: float) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})

    ax1.plot(df["ts"], df["hl_mark"], label="HL Mark", color="#1d4ed8", linewidth=1.8)
    ax1.plot(df["ts"], df["hl_oracle"], label="HL Oracle (derived)", color="#111827", linewidth=1.4, alpha=0.8)
    ax1.plot(df["ts"], df["fair_mark"], label="Fair Mark", color="#f97316", linewidth=1.6)

    buy = df[df["action"] == "BUY"]
    sell = df[df["action"] == "SELL"]
    ax1.scatter(buy["ts"], buy["hl_mark"], marker="^", color="#16a34a", s=28, label="BUY signal")
    ax1.scatter(sell["ts"], sell["hl_mark"], marker="v", color="#dc2626", s=28, label="SELL signal")

    ax1.set_title("April 2026: Hyperliquid xyz:CL Trading Signal (Mark vs Oracle vs Fair Mark)")
    ax1.set_ylabel("Price ($)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", ncol=2)

    ax2.plot(df["ts"], df["edge"], color="#0f766e", linewidth=1.5, label="Edge = MarketSpread - FairSpread")
    ax2.axhline(0.0, color="#111827", linewidth=1.0)
    ax2.axhline(threshold, color="#16a34a", linestyle="--", linewidth=1.0, label=f"+Threshold ({threshold:.2f})")
    ax2.axhline(-threshold, color="#dc2626", linestyle="--", linewidth=1.0, label=f"-Threshold (-{threshold:.2f})")
    ax2.fill_between(df["ts"], threshold, df["edge"], where=df["edge"] >= threshold, color="#16a34a", alpha=0.12)
    ax2.fill_between(df["ts"], -threshold, df["edge"], where=df["edge"] <= -threshold, color="#dc2626", alpha=0.12)
    ax2.set_ylabel("Edge ($)")
    ax2.set_xlabel("Timestamp (UTC)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right")

    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_key_dashboard(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(df["ts"], df["CLK26.NYM"], color="#1d4ed8", linewidth=1.4, label="CME Front (CLK26)")
    ax1.plot(df["ts"], df["CLM26.NYM"], color="#f59e0b", linewidth=1.4, label="CME Back (CLM26)")
    ax1b = ax1.twinx()
    ax1b.plot(df["ts"], df["calendar_spread"], color="#7c3aed", linewidth=1.2, alpha=0.8, label="Calendar spread")
    ax1.set_title("CME Front/Back + Calendar Spread")
    ax1.set_ylabel("Futures Price ($)")
    ax1b.set_ylabel("Calendar ($)")
    ax1.grid(True, alpha=0.22)
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper right", fontsize=9)

    ax2.plot(df["ts"], df["funding_rate"] * 10000, color="#dc2626", linewidth=1.2, label="Funding (bps/hour)")
    ax2.plot(df["ts"], df["hl_premium"] * 10000, color="#0f766e", linewidth=1.1, alpha=0.85, label="Premium (bps)")
    ax2.axhline(0, color="#111827", linewidth=1.0)
    ax2.set_title("Hyperliquid Funding & Premium")
    ax2.set_ylabel("Basis Points")
    ax2.grid(True, alpha=0.22)
    ax2.legend(loc="upper right", fontsize=9)

    ax3.plot(df["ts"], df["market_spread"], color="#111827", linewidth=1.3, label="Market spread")
    ax3.plot(df["ts"], df["fair_spread"], color="#f97316", linewidth=1.3, label="Fair spread")
    ax3.plot(df["ts"], df["roll_spread"], color="#2563eb", linewidth=1.0, alpha=0.9, label="Roll spread")
    ax3.plot(df["ts"], df["baseline_spread"], color="#16a34a", linewidth=1.0, alpha=0.9, label="Baseline spread")
    ax3.set_title("Spread Decomposition")
    ax3.set_ylabel("Spread ($)")
    ax3.grid(True, alpha=0.22)
    ax3.legend(loc="upper right", fontsize=9)

    action_num = df["action"].map({"SELL": -1, "HOLD": 0, "BUY": 1}).astype(float)
    ax4.step(df["ts"], action_num, where="post", color="#7c2d12", linewidth=1.4, label="Signal state")
    ax4.fill_between(df["ts"], 0, action_num, where=action_num > 0, step="post", color="#16a34a", alpha=0.2)
    ax4.fill_between(df["ts"], 0, action_num, where=action_num < 0, step="post", color="#dc2626", alpha=0.2)
    ax4.plot(df["ts"], df["front_weight"], color="#0ea5e9", linewidth=1.2, label="Oracle front weight")
    ax4.set_title("Signal Regime + Roll Weight")
    ax4.set_ylabel("Signal (-1/0/+1), Weight")
    ax4.grid(True, alpha=0.22)
    ax4.legend(loc="upper right", fontsize=9)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    fig.suptitle("April 2026 Key Data Dashboard — Hyperliquid xyz:CL vs CME", fontsize=15, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build April dataset and signal visualizations.")
    parser.add_argument("--start", default="2026-04-01T00:00:00+00:00", help="ISO start timestamp UTC")
    parser.add_argument("--end", default=None, help="ISO end timestamp UTC (default: now)")
    parser.add_argument("--tau", type=float, default=16.0, help="Funding time constant (hours)")
    parser.add_argument("--threshold", type=float, default=0.10, help="Signal threshold ($)")
    parser.add_argument("--baseline", type=float, default=0.0, help="Fallback baseline spread ($)")
    parser.add_argument("--out-csv", default="april_2026_xyz_cl_signal_dataset.csv", help="Output CSV")
    parser.add_argument("--out-signal", default="april_2026_signal_chart.png", help="Output signal chart PNG")
    parser.add_argument("--out-dashboard", default="april_2026_key_dashboard.png", help="Output dashboard PNG")
    args = parser.parse_args()

    start = datetime.fromisoformat(args.start).astimezone(UTC)
    end = datetime.fromisoformat(args.end).astimezone(UTC) if args.end else datetime.now(UTC)

    cfg = FetchConfig(start=start, end=end)
    df = build_dataset(cfg=cfg, tau=args.tau, threshold=args.threshold, fallback_baseline=args.baseline)

    out_csv = Path(args.out_csv)
    out_signal = Path(args.out_signal)
    out_dashboard = Path(args.out_dashboard)

    df.to_csv(out_csv, index=False)
    plot_signal_chart(df, out_signal, threshold=args.threshold)
    plot_key_dashboard(df, out_dashboard)

    action_counts = df["action"].value_counts().to_dict()
    print(f"Saved dataset: {out_csv} ({len(df)} rows)")
    print(f"Saved signal chart: {out_signal}")
    print(f"Saved key dashboard: {out_dashboard}")
    print(f"Window: {df['ts'].iloc[0]} -> {df['ts'].iloc[-1]}")
    print(f"Signal counts: {action_counts}")


if __name__ == "__main__":
    main()
