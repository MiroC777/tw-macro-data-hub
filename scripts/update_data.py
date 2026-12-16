import os
import time
import logging
from datetime import datetime, timedelta, timezone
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

REQUIRED_MACRO_COLS = [
    "TWII_open", "TWII_high", "TWII_low", "TWII_amount_bn",
    "txf_close", "foreign_txf_oi", "foreign_txf_oi_chg",
    "retail_mtx_ratio", "txf_night_close",
]


def get_http_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; DataHubBot/1.0)"})
    return session


def get_start_date(csv_path: str, lookback_days: int = 14, required_cols: list = None) -> str:
    """若檔案不存在或缺少必要欄位，回傳 10 年前日期以觸發完整回補；否則僅回抓近 N 天"""
    ten_years_ago = (datetime.now() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")
    if os.path.exists(csv_path):
        try:
            header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
            if required_cols and any(c not in header_cols for c in required_cols):
                logging.info(f"偵測到 {csv_path} 缺少新欄位，啟動 10 年歷史自動回補...")
                return ten_years_ago
            df = pd.read_csv(csv_path, usecols=["date"])
            if not df.empty:
                last_date = pd.to_datetime(df["date"]).max()
                return (last_date - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        except Exception as e:
            logging.warning(f"讀取既有 {csv_path} 失敗，將重新建立 10 年資料: {e}")
    return ten_years_ago


def fetch_finmind_chunked(session: requests.Session, dataset: str, start_date: str, data_id: str = None, chunk_years: int = 2) -> pd.DataFrame:
    """分段向 FinMind 抓取資料，避免 10 年期貨大資料集逾時"""
    url = "https://api.finmindtrade.com/api/v4/data"
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(datetime.now().strftime("%Y-%m-%d"))
    frames = []
    cur = start_dt

    while cur <= end_dt:
        nxt = min(cur + timedelta(days=365 * chunk_years), end_dt)
        params = {
            "dataset": dataset,
            "start_date": cur.strftime("%Y-%m-%d"),
            "end_date": nxt.strftime("%Y-%m-%d"),
        }
        if data_id:
            params["data_id"] = data_id
        try:
            r = session.get(url, params=params, timeout=60)
            data = r.json().get("data", [])
            if data:
                frames.append(pd.DataFrame(data))
        except Exception as e:
            logging.warning(f"FinMind {dataset} ({data_id}) {cur.date()}~{nxt.date()} 抓取失敗: {e}")
        cur = nxt + timedelta(days=1)
        if cur <= end_dt:
            time.sleep(0.5)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_global_macro_yf(start_date: str) -> pd.DataFrame:
    logging.info(f"開始抓取 Yahoo Finance 全球行情與加權指數 OHLC (自 {start_date})...")
    raw = yf.download(list(MACRO_TICKERS.keys()), start=start_date, auto_adjust=False, progress=False, threads=True)
    result = pd.DataFrame()
    for yf_sym, col_name in MACRO_TICKERS.items():
        try:
            price_type = "Adj Close" if yf_sym == "0050.TW" else "Close"
            result[col_name] = raw[price_type][yf_sym] if isinstance(raw.columns, pd.MultiIndex) else raw[price_type]
        except Exception as e:
            logging.warning(f"無法解析 {yf_sym}: {e}")

    # 增補 1~3：加權指數開高低
    for col_out, yf_col in [("TWII_open", "Open"), ("TWII_high", "High"), ("TWII_low", "Low")]:
        try:
            result[col_out] = raw[yf_col]["^TWII"] if isinstance(raw.columns, pd.MultiIndex) else raw[yf_col]
        except Exception as e:
            logging.warning(f"無法解析 ^TWII {yf_col}: {e}")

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


def fetch_twse_chips_and_futures_finmind(session: requests.Session, start_date: str) -> pd.DataFrame:
    logging.info(f"開始抓取台股籌碼、大盤成交額與台指期/小台資料 (FinMind，自 {start_date})...")
    dfs = []

    # A. 大盤融資餘額 (元 -> 億元)
    df_m = fetch_finmind_chunked(session, "TaiwanStockTotalMarginPurchaseShortSale", start_date, chunk_years=5)
    if not df_m.empty and "name" in df_m.columns:
        df_m = df_m[df_m["name"] == "MarginPurchaseMoney"].copy()
        df_m["margin_balance_bn"] = (pd.to_numeric(df_m["TodayBalance"], errors="coerce") / 1e8).round(2)
        dfs.append(df_m[["date", "margin_balance_bn"]].drop_duplicates(subset=["date"]).set_index("date"))

    # B. 三大法人現貨買賣超 (元 -> 億元)
    df_i = fetch_finmind_chunked(session, "TaiwanStockTotalInstitutionalInvestors", start_date, chunk_years=5)
    if not df_i.empty and "name" in df_i.columns:
        df_i["net"] = (pd.to_numeric(df_i["buy"], errors="coerce") - pd.to_numeric(df_i["sell"], errors="coerce")) / 1e8
        piv = df_i.pivot_table(index="date", columns="name", values="net", aggfunc="sum")
        out_i = pd.DataFrame(index=piv.index)
        out_i["foreign_net_bn"] = piv.get("Foreign_Investor", 0) + piv.get("Foreign_Dealer_Self", 0)
        out_i["trust_net_bn"] = piv.get("Investment_Trust", 0)
        out_i["dealer_net_bn"] = piv.get("Dealer_self", 0) + piv.get("Dealer_Hedging", 0)
        dfs.append(out_i.round(2))

    # C. 增補 4：大盤成交金額 (元 -> 億元)
    df_taiex = fetch_finmind_chunked(session, "TaiwanStockPrice", start_date, data_id="TAIEX", chunk_years=5)
    if not df_taiex.empty and "Trading_money" in df_taiex.columns:
        df_taiex["TWII_amount_bn"] = (pd.to_numeric(df_taiex["Trading_money"], errors="coerce") / 1e8).round(2)
        dfs.append(df_taiex[["date", "TWII_amount_bn"]].drop_duplicates(subset=["date"]).set_index("date"))

    # D. 增補 5 & 9：台指期日盤 / 夜盤近月收盤價
    df_tx = fetch_finmind_chunked(session, "TaiwanFuturesDaily", start_date, data_id="TX", chunk_years=2)
    if not df_tx.empty and "contract_date" in df_tx.columns:
        df_tx = df_tx[~df_tx["contract_date"].astype(str).str.contains("/", na=False)].copy()
        df_tx["close"] = pd.to_numeric(df_tx["close"], errors="coerce")
        df_tx = df_tx[df_tx["close"] > 0].sort_values(["date", "contract_date"])

        # 日盤 (position) 近月收盤價
        tx_day = df_tx[df_tx["trading_session"] == "position"].groupby("date")["close"].first().rename("txf_close")
        dfs.append(tx_day.round(2).to_frame())

        # 夜盤 (after_market) 近月收盤價
        tx_night = df_tx[df_tx["trading_session"] == "after_market"].groupby("date")["close"].first().rename("txf_night_close")
        dfs.append(tx_night.round(2).to_frame())

    # E. 增補 6：外資台指期未平倉淨口數
    df_tx_inst = fetch_finmind_chunked(session, "TaiwanFuturesInstitutionalInvestors", start_date, data_id="TX", chunk_years=3)
    if not df_tx_inst.empty and "institutional_investors" in df_tx_inst.columns:
        df_f = df_tx_inst[df_tx_inst["institutional_investors"].isin(["外資", "Foreign_Investors", "Foreign_Investor"])].copy()
        if not df_f.empty:
            df_f["foreign_txf_oi"] = (
                pd.to_numeric(df_f["long_open_interest_balance_volume"], errors="coerce")
                - pd.to_numeric(df_f["short_open_interest_balance_volume"], errors="coerce")
            )
            dfs.append(df_f.groupby("date")["foreign_txf_oi"].sum().round(0).to_frame())

    # F. 增補 8：散戶小台多空比 (%) = (-三大法人小台淨未平倉 / 全市場小台總未平倉) * 100
    df_mtx_inst = fetch_finmind_chunked(session, "TaiwanFuturesInstitutionalInvestors", start_date, data_id="MTX", chunk_years=3)
    df_mtx_daily = fetch_finmind_chunked(session, "TaiwanFuturesDaily", start_date, data_id="MTX", chunk_years=2)
    if not df_mtx_inst.empty and not df_mtx_daily.empty:
        df_mtx_inst["net_oi"] = (
            pd.to_numeric(df_mtx_inst["long_open_interest_balance_volume"], errors="coerce")
            - pd.to_numeric(df_mtx_inst["short_open_interest_balance_volume"], errors="coerce")
        )
        inst_mtx_net = df_mtx_inst.groupby("date")["net_oi"].sum()

        df_mtx_d = df_mtx_daily[
            (df_mtx_daily["trading_session"] == "position")
            & (~df_mtx_daily["contract_date"].astype(str).str.contains("/", na=False))
        ].copy()
        df_mtx_d["open_interest"] = pd.to_numeric(df_mtx_d["open_interest"], errors="coerce")
        total_mtx_oi = df_mtx_d.groupby("date")["open_interest"].sum()

        mtx_join = pd.concat([inst_mtx_net.rename("inst"), total_mtx_oi.rename("total")], axis=1)
        mtx_join = mtx_join[mtx_join["total"] > 0]
        retail_ratio = ((-mtx_join["inst"]) / mtx_join["total"] * 100).round(2).rename("retail_mtx_ratio")
        dfs.append(retail_ratio.to_frame())

    return pd.concat(dfs, axis=1) if dfs else pd.DataFrame()


def fetch_fred_series(session: requests.Session, series_id: str) -> pd.Series:
    from io import StringIO
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd=2016-01-01"
    r = session.get(url, headers={"User-Agent": "curl/8.5.0"}, timeout=30)
    r.raise_for_status()
    s = pd.read_csv(StringIO(r.text), index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


def merge_fed_net_liquidity(session: requests.Session, df: pd.DataFrame) -> pd.DataFrame:
    """新增 5 欄：fed_walcl_bn, fed_tga_bn, fed_rrp_bn, fed_net_liq_bn, fed_nl_4w_chg_pct（零前視 +2 天對齊）"""
    try:
        walcl = fetch_fred_series(session, "WALCL")
        tga   = fetch_fred_series(session, "WTREGEN")
        rrp   = fetch_fred_series(session, "RRPONTSYD")

        walcl_b = walcl / 1000.0 if walcl.max() > 50000 else walcl
        tga_b   = tga / 1000.0   if tga.max() > 50000   else tga
        rrp_b   = rrp / 1000.0   if rrp.max() > 50000   else rrp

        weekly = pd.DataFrame({"fed_walcl_bn": walcl_b})
        weekly["fed_tga_bn"] = tga_b.reindex(weekly.index, method="ffill")
        weekly["fed_rrp_bn"] = rrp_b.reindex(weekly.index, method="ffill")
        weekly = weekly.dropna()
        weekly["fed_net_liq_bn"] = weekly["fed_walcl_bn"] - weekly["fed_tga_bn"] - weekly["fed_rrp_bn"]
        weekly["fed_nl_4w_chg_pct"] = weekly["fed_net_liq_bn"].pct_change(4) * 100.0

        # H.4.1 週三數據於台北週五 05:30 公布 -> 延後 +2 天確保零前視
        weekly["fed_obs_date"] = weekly.index.strftime("%Y-%m-%d")
        weekly.index = weekly.index + pd.Timedelta(days=2)

        out = df.copy()
        dt_idx = pd.to_datetime(out["date"])
        aligned = weekly.reindex(dt_idx, method="ffill")
        for col in ["fed_walcl_bn", "fed_tga_bn", "fed_rrp_bn", "fed_net_liq_bn", "fed_nl_4w_chg_pct"]:
            out[col] = aligned[col].round(2).values
        out["fed_obs_date"] = aligned["fed_obs_date"].values
        logging.info("已併入 FRED Fed 淨流動性 5 欄。")
        return out
    except Exception as e:
        logging.warning(f"FRED 淨流動性抓取失敗，保留原欄位：{e}")
        return df


def update_global_macro(session: requests.Session):
    start_date = get_start_date(MACRO_CSV, lookback_days=14, required_cols=REQUIRED_MACRO_COLS)
    new_df = (
        fetch_global_macro_yf(start_date)
        .join(fetch_etf_panic_count(start_date), how="outer")
        .join(fetch_twse_chips_and_futures_finmind(session, start_date), how="outer")
    )
    new_df.index.name = "date"
    new_df = new_df.reset_index()

    if os.path.exists(MACRO_CSV):
        old_df = pd.read_csv(MACRO_CSV)
        if "margin_balance_bn" in old_df.columns:
            mask = pd.to_numeric(old_df["margin_balance_bn"], errors="coerce") > 50000
            old_df.loc[mask, "margin_balance_bn"] = (old_df.loc[mask, "margin_balance_bn"] / 1000).round(2)
        combined = pd.concat([old_df, new_df], ignore_index=True).sort_values("date").groupby("date", as_index=False).last()
    else:
        combined = new_df.sort_values("date")

    # 過濾週六 (5)、週日 (6)
    combined = combined[pd.to_datetime(combined["date"]).dt.weekday < 5].copy().sort_values("date")

    # 計算大盤融資餘額 5 日變動率 (%)
    if "margin_balance_bn" in combined.columns:
        combined["margin_5d_chg_pct"] = (combined["margin_balance_bn"].ffill().pct_change(periods=5) * 100).round(2)

    # 增補 7：計算外資台指期未平倉日增減口數（僅對有值的台股交易日相減）
    if "foreign_txf_oi" in combined.columns:
        valid_oi = pd.to_numeric(combined["foreign_txf_oi"], errors="coerce").dropna()
        combined["foreign_txf_oi_chg"] = np.nan
        combined.loc[valid_oi.index, "foreign_txf_oi_chg"] = valid_oi.diff().round(0)

    cutoff_date = (datetime.now() - timedelta(days=365 * 10)).strftime("%Y-%m-%d")
    combined = combined[combined["date"] >= cutoff_date].sort_values("date")
    combined = merge_fed_net_liquidity(session, combined)
    now_utc8 = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%dT%H:%M:%S+08:00")
    if "fetched_at_utc8" not in combined.columns:
        combined["fetched_at_utc8"] = now_utc8
    else:
        combined["fetched_at_utc8"] = combined["fetched_at_utc8"].fillna(now_utc8)
        combined.loc[combined["date"].isin(new_df["date"]), "fetched_at_utc8"] = now_utc8
    combined["tw_obs_date"] = combined["date"].where(pd.to_numeric(combined["TWII"], errors="coerce").notna()).ffill()
    combined["us_obs_date"] = combined["date"].where(
        pd.to_numeric(combined["SOX"], errors="coerce").notna() | pd.to_numeric(combined["VIX"], errors="coerce").notna()
    ).ffill()
    if "fed_obs_date" not in combined.columns:
        combined["fed_obs_date"] = combined["date"].where(pd.to_numeric(combined.get("fed_net_liq_bn"), errors="coerce").notna()).ffill()
    combined.to_csv(MACRO_CSV, index=False)
    logging.info(f"已更新 {MACRO_CSV}，共 {len(combined)} 筆交易日資料，欄位數：{len(combined.columns)}。")


LISTING_DATE_MAP = {}


def get_twse_top100_list(session: requests.Session) -> dict:
    logging.info("向 TWSE OpenAPI 取得上市公司市值前 100 大名單...")
    df_info = pd.DataFrame(session.get("https://openapi.twse.com.tw/v1/opendata/t187ap03_L", timeout=30).json())
    df_price = pd.DataFrame(session.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=30).json())
    df_info = df_info[df_info["公司代號"].str.match(r"^\d{4}$", na=False)].copy()
    for _, _r in df_info.iterrows():
        _tk = str(_r.get("\u516c\u53f8\u4ee3\u865f", "")).strip()
        _ld = "".join(ch for ch in str(_r.get("\u4e0a\u5e02\u65e5\u671f", "")) if ch.isdigit())
        if _tk and len(_ld) == 8:
            LISTING_DATE_MAP[_tk] = f"{_ld[:4]}-{_ld[4:6]}-{_ld[6:8]}"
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
    c_num = pd.to_numeric(combined["close"], errors="coerce")
    ac_num = pd.to_numeric(combined["adj_close"], errors="coerce")
    ratio = np.where((c_num > 0) & ac_num.notna(), ac_num / c_num, 1.0)
    combined["adj_open"] = (pd.to_numeric(combined["open"], errors="coerce") * ratio).round(4)
    combined["adj_high"] = (pd.to_numeric(combined["high"], errors="coerce") * ratio).round(4)
    combined["adj_low"] = (pd.to_numeric(combined["low"], errors="coerce") * ratio).round(4)
    if "listing_date" not in combined.columns:
        combined["listing_date"] = ""
    mapped_ld = combined["ticker"].astype(str).map(LISTING_DATE_MAP)
    combined["listing_date"] = mapped_ld.fillna(combined["listing_date"].fillna(""))
    combined["is_listed"] = (combined["listing_date"] == "") | (combined["date"] >= combined["listing_date"])
    _o = pd.to_numeric(combined["open"], errors="coerce")
    _h = pd.to_numeric(combined["high"], errors="coerce")
    _l = pd.to_numeric(combined["low"], errors="coerce")
    _c = pd.to_numeric(combined["close"], errors="coerce")
    _v = pd.to_numeric(combined["volume"], errors="coerce").fillna(0)
    _bad_ohlc = (_o < _l - 1e-6) | (_o > _h + 1e-6) | (_c < _l - 1e-6) | (_c > _h + 1e-6) | (_h < _l - 1e-6)
    _flags = []
    for _is_l, _bo, _zv in zip(combined["is_listed"].tolist(), _bad_ohlc.tolist(), (_v <= 0).tolist()):
        _f = []
        if not _is_l:
            _f.append("PRE_LISTING")
        if _bo:
            _f.append("OHLC_INCONSISTENT")
        if _zv:
            _f.append("ZERO_VOLUME")
        _flags.append("|".join(_f) if _f else "OK")
    combined["data_flag"] = _flags
    combined.to_csv(TOP100_CSV, index=False)
    logging.info(f"已更新 {TOP100_CSV}，共 {len(combined)} 筆個股日線資料。")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    http_session = get_http_session()
    update_global_macro(http_session)
    update_twse_top100(http_session)