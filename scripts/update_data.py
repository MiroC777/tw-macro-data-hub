import os
import time
import logging
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

DATA_DIR = "data"
MACRO_CSV = os.path.join(DATA_DIR, "global_macro_daily.csv")
TOP100_CSV = os.path.join(DATA_DIR, "twse_top100_daily.csv")

MACRO_TICKERS = {
    "^TWII": "TWII",
    "^SOX": "SOX",
    "^VIX": "VIX",
    "TWD=X": "USDTWD",
    "^TNX": "US10Y",
    "TLT": "TLT",
    "GC=F": "GOLD",
    "CL=F": "WTI",
    "0050.TW": "ETF0050_ADJ",
}

TOP10_PASSIVE_ETFS = [
    "0050.TW", "0056.TW", "00878.TW", "00919.TW", "00929.TW",
    "006208.TW", "00713.TW", "00940.TW", "00881.TW", "00692.TW",
]


def get_http_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; DataHubBot/1.0)"})
    return session


def get_start_date(csv_path: str, lookback_days: int = 14) -> str:
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, usecols=["date"])
            if not df.empty:
                last_date = pd.to_datetime(df["date"]).max()
                return (last_date - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        except Exception as e:
            logging.warning(f"讀取既有 {csv_path} 失敗，將重新建立 10 年資料: {e}")
    return (datetime.now() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")


def fetch_global_macro_yf(start_date: str) -> pd.DataFrame:
    logging.info(f"開始抓取 Yahoo Finance 全球行情 (自 {start_date})...")
    raw = yf.download(list(MACRO_TICKERS.keys()), start=start_date, auto_adjust=False, progress=False, threads=True)
    result = pd.DataFrame()
    for yf_sym, col_name in MACRO_TICKERS.items():
        try:
            price_type = "Adj Close" if yf_sym == "0050.TW" else "Close"
            result[col_name] = raw[price_type][yf_sym] if isinstance(raw.columns, pd.MultiIndex) else raw[price_type]
        except Exception as e:
            logging.warning(f"無法解析 {yf_sym}: {e}")
    result.index = pd.to_datetime(result.index).strftime("%Y-%m-%d")
    result.index.name = "date"
    return result.round(4)


def fetch_etf_panic_count(start_date: str) -> pd.Series:
    calc_start = (pd.to_datetime(start_date) - timedelta(days=45)).strftime("%Y-%m-%d")
    logging.info(f"開始計算被動 ETF 恐慌指標 (自 {calc_start})...")
    raw = yf.download(TOP10_PASSIVE_ETFS, start=calc_start, auto_adjust=False, progress=False, threads=True)
    if raw.empty:
        return pd.Series(dtype=float, name="etf_panic_count")
    pct_chg = raw["Close"].pct_change()
    vol_ma20 = raw["Volume"].rolling(window=20, min_periods=10).mean()
    panic_count = ((pct_chg <= -0.01) & (raw["Volume"] >= vol_ma20 * 1.5)).sum(axis=1)
    panic_count.index = pd.to_datetime(panic_count.index).strftime("%Y-%m-%d")
    panic_count.name = "etf_panic_count"
    return panic_count[panic_count.index >= start_date]


def fetch_twse_chips_finmind(session: requests.Session, start_date: str) -> pd.DataFrame:
    logging.info(f"開始抓取台股籌碼資料 (FinMind，自 {start_date})...")
    url = "https://api.finmindtrade.com/api/v4/data"
    dfs = []
    try:
        r1 = session.get(url, params={"dataset": "TaiwanStockTotalMarginPurchaseShortSale", "start_date": start_date}, timeout=30)
        data1 = r1.json().get("data", [])
        if data1:
            df_m = pd.DataFrame(data1)
            df_m = df_m[df_m["name"] == "MarginPurchaseMoney"].copy()
            # 原始單位為元 -> 除以 1e8 轉換為億元
            df_m["margin_balance_bn"] = (pd.to_numeric(df_m["TodayBalance"], errors="coerce") / 1e8).round(2)
            dfs.append(df_m[["date", "margin_balance_bn"]].drop_duplicates(subset=["date"]).set_index("date"))
    except Exception as e:
        logging.warning(f"FinMind 融資資料抓取失敗: {e}")

    try:
        r2 = session.get(url, params={"dataset": "TaiwanStockTotalInstitutionalInvestors", "start_date": start_date}, timeout=30)
        data2 = r2.json().get("data", [])
        if data2:
            df_i = pd.DataFrame(data2)
            df_i["net"] = (pd.to_numeric(df_i["buy"], errors="coerce") - pd.to_numeric(df_i["sell"], errors="coerce")) / 1e8
            piv = df_i.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
            out_i = pd.DataFrame(index=piv.index)
            out_i["foreign_net_bn"] = piv.get("Foreign_Investor", 0) + piv.get("Foreign_Dealer_Self", 0)
            out_i["trust_net_bn"] = piv.get("Investment_Trust", 0)
            out_i["dealer_net_bn"] = piv.get("Dealer_self", 0) + piv.get("Dealer_Hedging", 0)
            dfs.append(out_i.round(2))
    except Exception as e:
        logging.warning(f"FinMind 三大法人資料抓取失敗: {e}")

    return pd.concat(dfs, axis=1) if dfs else pd.DataFrame()


def update_global_macro(session: requests.Session):
    start_date = get_start_date(MACRO_CSV, lookback_days=14)
    new_df = fetch_global_macro_yf(start_date).join(fetch_etf_panic_count(start_date), how="outer").join(fetch_twse_chips_finmind(session, start_date), how="outer")
    new_df.index.name = "date"
    new_df = new_df.reset_index()

    if os.path.exists(MACRO_CSV):
        old_df = pd.read_csv(MACRO_CSV)
        # 自動修正既有歷史資料中多出 1,000 倍的融資餘額
        if "margin_balance_bn" in old_df.columns:
            mask = pd.to_numeric(old_df["margin_balance_bn"], errors="coerce") > 50000
            old_df.loc[mask, "margin_balance_bn"] = (old_df.loc[mask, "margin_balance_bn"] / 1000).round(2)
        combined = pd.concat([old_df, new_df], ignore_index=True).sort_values("date").groupby("date", as_index=False).last()
    else:
        combined = new_df.sort_values("date")

    # 過濾週六 (5)、週日 (6) 的日期列
    combined = combined[pd.to_datetime(combined["date"]).dt.weekday < 5].copy()

    # 計算大盤融資餘額 5 日變動率 (%)
    if "margin_balance_bn" in combined.columns:
        combined["margin_5d_chg_pct"] = (combined["margin_balance_bn"].ffill().pct_change(periods=5) * 100).round(2)

    cutoff_date = (datetime.now() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")
    combined = combined[combined["date"] >= cutoff_date].sort_values("date")
    combined.to_csv(MACRO_CSV, index=False)
    logging.info(f"已更新 {MACRO_CSV}，共 {len(combined)} 筆交易日資料。")


def get_twse_top100_list(session: requests.Session) -> dict:
    logging.info("向 TWSE OpenAPI 取得上市公司市值前 100 大名單...")
    df_info = pd.DataFrame(session.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", timeout=30).json())
    df_price = pd.DataFrame(session.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=30).json())
    df_info = df_info[df_info["公司代號"].str.match(r"^\d{4}$", na=False)].copy()
    df_info["shares"] = pd.to_numeric(df_info["已發行普通股數或TDR原股發行股數"], errors="coerce")
    df_price["close"] = pd.to_numeric(df_price["ClosingPrice"], errors="coerce")
    merged = pd.merge(df_info[["公司代號", "公司簡稱", "shares"]], df_price[["Code", "close"]], left_on="公司代號", right_on="Code", how="inner")
    merged["mkt_cap"] = merged["shares"] * merged["close"]
    top100 = merged.dropna(subset=["mkt_cap"]).sort_values("mkt_cap", ascending=False).head(100)
    return {f"{row['公司代號']}.TW": row["公司簡稱"] for _, row in top100.iterrows()}


def update_twse_top100(session: requests.Session):
    try:
        top100_map = get_twse_top100_list(session)
    except Exception as e:
        logging.error(f"無法取得 TWSE Top 100 名單: {e}")
        return

    start_date = get_start_date(TOP100_CSV, lookback_days=10)
    tickers = list(top100_map.keys())
    frames = []
    for i in range(0, len(tickers), 20):
        batch = tickers[i : i + 20]
        try:
            raw = yf.download(batch, start=start_date, auto_adjust=False, progress=False, threads=True)
            if raw.empty:
                continue
            for sym in batch:
                try:
                    sub = pd.DataFrame({
                        "open": raw["Open"][sym], "high": raw["High"][sym], "low": raw["Low"][sym],
                        "close": raw["Close"][sym], "volume": raw["Volume"][sym], "adj_close": raw["Adj Close"][sym],
                    }).dropna(subset=["close"])
                    if sub.empty:
                        continue
                    sub = sub.reset_index()
                    sub["date"] = pd.to_datetime(sub["Date"]).dt.strftime("%Y-%m-%d")
                    sub["ticker"] = sym.replace(".TW", "")
                    sub["name"] = top100_map[sym]
                    frames.append(sub[["date", "ticker", "name", "open", "high", "low", "close", "volume", "adj_close"]])
                except Exception:
                    continue
        except Exception as e:
            logging.warning(f"批次 {i} 下載失敗: {e}")
        time.sleep(1.5)

    if not frames:
        return

    new_df = pd.concat(frames, ignore_index=True)
    for col in ["open", "high", "low", "close", "adj_close"]:
        new_df[col] = new_df[col].round(2)
    new_df["volume"] = new_df["volume"].fillna(0).astype("int64")

    if os.path.exists(TOP100_CSV):
        combined = pd.concat([pd.read_csv(TOP100_CSV, dtype={"ticker": str}), new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date", "ticker"], keep="last")
    else:
        combined = new_df

    cutoff_date = (datetime.now() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")
    combined = combined[combined["date"] >= cutoff_date].sort_values(["date", "ticker"])
    combined.to_csv(TOP100_CSV, index=False)
    logging.info(f"已更新 {TOP100_CSV}，共 {len(combined)} 筆個股日線資料。")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    http_session = get_http_session()
    update_global_macro(http_session)
    update_twse_top100(http_session)