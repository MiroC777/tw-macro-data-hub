#!/usr/bin/env python3
"""
Stage 1 Automation Data Guardrails Updater for tw-macro-data-hub.
"""

import io
import os
import re
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests

TW_TZ = timezone(timedelta(hours=8))
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
}

TWSE_ENDPOINTS = {
    "punish": "https://openapi.twse.com.tw/v1/announcement/punish",
    "notice": "https://openapi.twse.com.tw/v1/announcement/notice",
    "exdiv": "https://openapi.twse.com.tw/v1/exchangeReport/TWT48U_ALL",
}


def roc_to_iso(roc_str: str) -> str:
    s = re.sub(r"[^0-9]", "", str(roc_str or ""))
    if len(s) == 7:
        y = int(s[:3]) + 1911
        return f"{y:04d}-{s[3:5]}-{s[5:7]}"
    return ""


def parse_period_active(period_str: str, ref_date: str) -> bool:
    parts = re.split(r"[～~\-]", str(period_str or ""))
    if len(parts) != 2:
        return False
    start_iso, end_iso = roc_to_iso(parts[0]), roc_to_iso(parts[1])
    return bool(start_iso and end_iso and start_iso <= ref_date <= end_iso)


def fetch_json(url: str) -> list:
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"[WARN] Failed to fetch {url}: {e}")
        return []


def build_guardrails(top100_csv_path: str, out_dir: str = "data"):
    os.makedirs(out_dir, exist_ok=True)
    if str(top100_csv_path).startswith("http"):
        resp = requests.get(top100_csv_path, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), dtype={"ticker": str})
    else:
        df = pd.read_csv(top100_csv_path, dtype={"ticker": str})

    df["ticker"] = df["ticker"].str.strip()
    dates = sorted(df["date"].dropna().unique())
    if len(dates) < 2:
        raise RuntimeError("twse_top100_daily.csv needs at least 2 trading dates.")
    latest_date, prev_date = dates[-1], dates[-2]

    cur = df[df["date"] == latest_date].copy()
    prv = df[df["date"] == prev_date][["ticker", "close"]].rename(columns={"close": "prev_close"})
    merged = cur.merge(prv, on="ticker", how="left")
    merged["pct_chg"] = (merged["close"] / merged["prev_close"] - 1.0) * 100.0
    merged["adj_factor"] = (merged["adj_close"] / merged["close"]).round(6)

    latest_dt = datetime.strptime(latest_date, "%Y-%m-%d")
    next_3d = (latest_dt + timedelta(days=3)).strftime("%Y-%m-%d")

    punish_map = {}
    for row in fetch_json(TWSE_ENDPOINTS["punish"]):
        code = str(row.get("Code", "")).strip()
        period = str(row.get("DispositionPeriod", "")).strip()
        if code and parse_period_active(period, latest_date):
            punish_map[code] = period

    notice_set = {
        str(row.get("Code", "")).strip()
        for row in fetch_json(TWSE_ENDPOINTS["notice"])
        if str(row.get("Code", "")).strip()
    }

    exdiv_map = {}
    for row in fetch_json(TWSE_ENDPOINTS["exdiv"]):
        code = str(row.get("Code", "")).strip()
        ex_iso = roc_to_iso(row.get("Date", ""))
        if code and latest_date < ex_iso <= next_3d:
            exdiv_map[code] = f"{ex_iso}({row.get('Exdividend', '')})"

    records = []
    for _, r in merged.iterrows():
        t = r["ticker"]
        pct = r["pct_chg"]
        is_punished = int(t in punish_map)
        is_notice = int(t in notice_set)
        upcoming_exdiv = exdiv_map.get(t, "")
        is_exdiv_soon = int(bool(upcoming_exdiv))

        if pd.notna(pct) and pct >= 9.5:
            limit_flag = "LIMIT_UP"
        elif pd.notna(pct) and pct <= -9.5:
            limit_flag = "LIMIT_DOWN"
        else:
            limit_flag = ""

        reasons = []
        if is_punished:
            reasons.append(f"PUNISHED({punish_map[t]})")
        if limit_flag:
            reasons.append(limit_flag)
        if is_exdiv_soon:
            reasons.append(f"EXDIV_SOON({upcoming_exdiv})")
        if pd.isna(r["close"]) or r["volume"] <= 0:
            reasons.append("ZERO_VOL_OR_NA")

        records.append({
            "date": latest_date,
            "ticker": t,
            "name": r["name"],
            "close": r["close"],
            "adj_factor": r["adj_factor"],
            "pct_chg": round(pct, 2) if pd.notna(pct) else None,
            "is_punished": is_punished,
            "is_notice": is_notice,
            "upcoming_exdiv": upcoming_exdiv,
            "limit_flag": limit_flag,
            "tradable_for_auto": int(len(reasons) == 0),
            "block_reason": ";".join(reasons),
        })

    guard_df = pd.DataFrame(records).sort_values("ticker")
    guard_path = os.path.join(out_dir, "twse_guardrails_daily.csv")
    if os.path.exists(guard_path):
        old_df = pd.read_csv(guard_path, dtype={"ticker": str})
        old_df = old_df[old_df["date"] != latest_date]
        guard_df = pd.concat([old_df, guard_df], ignore_index=True).sort_values(["date", "ticker"])
    guard_df.to_csv(guard_path, index=False, encoding="utf-8-sig")

    today_rows = guard_df[guard_df["date"] == latest_date]
    n_tickers = len(today_rows)
    n_blocked = int((today_rows["tradable_for_auto"] == 0).sum())
    n_na = int(today_rows["close"].isna().sum())
    data_ok = int(n_tickers >= 95 and n_na == 0)

    health_row = pd.DataFrame([{
        "date": latest_date,
        "updated_tw": datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "ticker_count": n_tickers,
        "blocked_count": n_blocked,
        "na_close_count": n_na,
        "punished_count": int(today_rows["is_punished"].sum()),
        "exdiv_soon_count": int((today_rows["upcoming_exdiv"] != "").sum()),
        "data_ok": data_ok,
    }])

    health_path = os.path.join(out_dir, "twse_data_health_log.csv")
    if os.path.exists(health_path):
        old_h = pd.read_csv(health_path)
        old_h = old_h[old_h["date"] != latest_date]
        health_row = pd.concat([old_h, health_row], ignore_index=True).sort_values("date")
    health_row.to_csv(health_path, index=False, encoding="utf-8-sig")
    print(f"[OK] {latest_date}: {n_tickers} tickers | blocked={n_blocked} | data_ok={data_ok}")


if __name__ == "__main__":
    default_csv = "data/twse_top100_daily.csv"
    if not os.path.exists(default_csv):
        default_csv = "https://raw.githubusercontent.com/MiroC777/tw-macro-data-hub/main/data/twse_top100_daily.csv"
    build_guardrails(default_csv, out_dir="data")