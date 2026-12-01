"""Daily market data + setup scanner.

Outputs (in data/):
  meta.json        - run time, counts, errors
  watchlist.json   - per watchlist ticker: last 60 daily + 26 weekly candles, indicators, levels, gaps, premarket, earnings
  scan.csv         - indicators for the whole universe (S&P 500 + Nasdaq 100)
  setups.json      - candidate entries (breakout / pullback) with entry, stop, target, R:R, size, earnings date
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import time
from datetime import datetime, timezone, date

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
CONFIG = os.path.join(ROOT, "config")

RISK_USD = float(os.environ.get("RISK_USD", "865"))     # ~1% of account (2 730 ILS)
TARGET_PCT = float(os.environ.get("TARGET_PCT", "0.20"))  # strategy target +20%
MIN_RR = 2.0
MAX_STOP_PCT = 0.08          # skip setups with stop farther than 8%
MIN_PRICE = 10.0
MIN_DOLLAR_VOL = 20e6
MAX_POSITION_USD = float(os.environ.get("MAX_POSITION_USD", "12000"))  # ~15% of account per idea
MIN_STOP_ATR = 1.0           # stop at least 1 ATR below entry (avoid noise stops)
EARNINGS_BUFFER_DAYS = 45    # earnings must be after the ~6 week holding window
AI_HW_INDUSTRIES = ("Semiconductors", "Semiconductor", "Technology Hardware")

errors: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- universe
def read_watchlist() -> list[str]:
    out = []
    with open(os.path.join(CONFIG, "watchlist.txt"), encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    return out


def load_universe() -> pd.DataFrame:
    """S&P 500 + Nasdaq 100 from Wikipedia; falls back to cached config/universe.csv."""
    cache = os.path.join(CONFIG, "universe.csv")
    try:
        import requests
        hdr = {"User-Agent": "Mozilla/5.0 (market-data bot)"}
        sp_html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=hdr, timeout=30).text
        sp = pd.read_html(io.StringIO(sp_html), attrs={"id": "constituents"})[0]
        sp = sp.rename(columns={"Symbol": "ticker", "GICS Sector": "sector", "GICS Sub-Industry": "industry", "Security": "name"})
        sp = sp[["ticker", "name", "sector", "industry"]]
        nq_html = requests.get("https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies", headers=hdr, timeout=30).text
        nq = None
        for t in pd.read_html(io.StringIO(nq_html)):
            if isinstance(t.columns, pd.MultiIndex):
                t.columns = [str(c[-1]) for c in t.columns]
            t.columns = [str(c).strip() for c in t.columns]
            tcol = next((c for c in t.columns if c.lower().startswith(("ticker", "symbol"))), None)
            if tcol and 90 <= len(t) <= 110:
                ren = {tcol: "ticker"}
                for c in t.columns:
                    cl = c.lower()
                    if cl.startswith("company") or cl.startswith("security"):
                        ren[c] = "name"
                    elif ("sector" in cl or cl.startswith("icb industry")) and "sub" not in cl:
                        ren[c] = "sector"
                    elif "sub-industry" in cl or "subsector" in cl or "sub-sector" in cl:
                        ren[c] = "industry"
                nq = t.rename(columns=ren)
                break
        if nq is None:
            errors.append("nasdaq-100 table not found on wikipedia")
        frames = [sp]
        if nq is not None:
            for c in ["name", "sector", "industry"]:
                if c not in nq.columns:
                    nq[c] = ""
            frames.append(nq[["ticker", "name", "sector", "industry"]])
        uni = pd.concat(frames).drop_duplicates("ticker")
        uni["ticker"] = uni["ticker"].astype(str).str.replace(".", "-", regex=False).str.strip()
        if len(uni) > 400:
            uni.to_csv(cache, index=False)
            return uni.reset_index(drop=True)
        raise RuntimeError(f"universe too small: {len(uni)}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"universe from wikipedia failed: {e}")
        if os.path.exists(cache):
            return pd.read_csv(cache)
        return pd.DataFrame(columns=["ticker", "name", "sector", "industry"])


# ---------------------------------------------------------------- download
def download_daily(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out: dict[str, pd.DataFrame] = {}
    chunk = 100
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                df = yf.download(part, period=period, interval="1d", group_by="ticker",
                                 auto_adjust=False, threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    errors.append(f"download chunk {i}: {e}")
                    df = None
                time.sleep(5)
        if df is None or df.empty:
            continue
        for t in part:
            try:
                d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                d = d.dropna(subset=["Close"])
                if len(d) > 30:
                    out[t] = d[["Open", "High", "Low", "Close", "Volume"]].copy()
            except Exception:  # noqa: BLE001
                pass
        time.sleep(1)
    return out


def premarket_prices(tickers: list[str]) -> dict[str, dict]:
    import yfinance as yf
    res: dict[str, dict] = {}
    try:
        df = yf.download(tickers, period="1d", interval="5m", prepost=True, group_by="ticker",
                         auto_adjust=False, threads=True, progress=False)
    except Exception as e:  # noqa: BLE001
        errors.append(f"premarket: {e}")
        return res
    for t in tickers:
        try:
            d = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            d = d.dropna(subset=["Close"])
            if d.empty:
                continue
            last = d.iloc[-1]
            res[t] = {"price": round(float(last["Close"]), 4),
                      "time_utc": d.index[-1].tz_convert("UTC").strftime("%Y-%m-%d %H:%M") if d.index.tz is not None else str(d.index[-1]),
                      "volume_session": int(d["Volume"].sum())}
        except Exception:  # noqa: BLE001
            pass
    return res


def next_earnings(ticker: str) -> str | None:
    import yfinance as yf
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if ed:
                ds = [d for d in ed if isinstance(d, (date, datetime))]
                if ds:
                    return min(ds).isoformat()[:10]
    except Exception:  # noqa: BLE001
        pass
    try:
        ed = yf.Ticker(ticker).get_earnings_dates(limit=6)
        if ed is not None and not ed.empty:
            now = pd.Timestamp.now(tz=ed.index.tz)
            fut = ed.index[ed.index >= now - pd.Timedelta(days=1)]
            if len(fut):
                return fut.min().strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------- indicators
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(d: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = d["Close"].shift()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - pc).abs(), (d["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def swing_points(d: pd.DataFrame, lookback: int = 120, k: int = 3) -> tuple[list[float], list[float]]:
    x = d.tail(lookback)
    highs, lows = [], []
    h, l = x["High"].values, x["Low"].values
    for i in range(k, len(x) - k):
        if h[i] == max(h[i - k:i + k + 1]):
            highs.append(round(float(h[i]), 2))
        if l[i] == min(l[i - k:i + k + 1]):
            lows.append(round(float(l[i]), 2))
    return highs, lows


def open_gaps(d: pd.DataFrame, lookback: int = 40) -> list[dict]:
    """Unfilled gaps in the last N sessions."""
    x = d.tail(lookback + 1)
    gaps = []
    for i in range(1, len(x)):
        prev, cur = x.iloc[i - 1], x.iloc[i]
        after = x.iloc[i:]
        if cur["Low"] > prev["High"]:  # gap up: zone prev.High..cur.Low
            lo, hi = float(prev["High"]), float(cur["Low"])
            if after["Low"].min() > lo:
                gaps.append({"date": x.index[i].strftime("%Y-%m-%d"), "dir": "up", "from": round(lo, 2), "to": round(min(hi, after["Low"].min()), 2)})
        elif cur["High"] < prev["Low"]:  # gap down: zone cur.High..prev.Low
            lo, hi = float(cur["High"]), float(prev["Low"])
            if after["High"].max() < hi:
                gaps.append({"date": x.index[i].strftime("%Y-%m-%d"), "dir": "down", "from": round(max(lo, after["High"].max()), 2), "to": round(hi, 2)})
    return gaps


def metrics(d: pd.DataFrame, spy: pd.DataFrame | None) -> dict:
    c = d["Close"]
    last = d.iloc[-1]
    a = atr(d)
    vol50 = d["Volume"].tail(50).mean()
    m = {
        "date": d.index[-1].strftime("%Y-%m-%d"),
        "close": float(last["Close"]),
        "chg_1d": float(c.iloc[-1] / c.iloc[-2] - 1) if len(c) > 1 else None,
        "chg_5d": float(c.iloc[-1] / c.iloc[-6] - 1) if len(c) > 5 else None,
        "chg_21d": float(c.iloc[-1] / c.iloc[-22] - 1) if len(c) > 21 else None,
        "ema20": float(c.ewm(span=20, adjust=False).mean().iloc[-1]),
        "sma50": float(c.tail(50).mean()) if len(c) >= 50 else None,
        "sma200": float(c.tail(200).mean()) if len(c) >= 200 else None,
        "atr14": float(a.iloc[-1]),
        "atr_pct": float(a.iloc[-1] / c.iloc[-1]),
        "rsi14": float(rsi(c).iloc[-1]),
        "high20": float(d["High"].tail(20).max()),
        "low10": float(d["Low"].tail(10).min()),
        "low20": float(d["Low"].tail(20).min()),
        "high52w": float(d["High"].tail(252).max()),
        "low52w": float(d["Low"].tail(252).min()),
        "vol_ratio": float(last["Volume"] / vol50) if vol50 else None,
        "dollar_vol50": float((d["Close"] * d["Volume"]).tail(50).mean()),
        "range10_pct": float(d["High"].tail(10).max() / d["Low"].tail(10).min() - 1),
    }
    if spy is not None and len(spy) > 63 and len(c) > 63:
        s = spy["Close"].reindex(c.index).ffill()
        m["rs_63d"] = float((c.iloc[-1] / c.iloc[-64]) / (s.iloc[-1] / s.iloc[-64]) - 1)
    else:
        m["rs_63d"] = None
    return m


def rnd(v, n=2):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return None
    return round(v, n) if isinstance(v, float) else v


# ---------------------------------------------------------------- setups
def find_setups(t: str, d: pd.DataFrame, m: dict) -> list[dict]:
    out = []
    close, a = m["close"], m["atr14"]
    if not m["sma50"] or not m["sma200"]:
        return out
    uptrend = close > m["sma50"] > m["sma200"]
    if not uptrend:
        return out

    def build(kind: str, entry: float, stop: float, order: str, why: str):
        stop = min(stop, entry - MIN_STOP_ATR * a)
        if stop <= 0:
            return
        risk = entry - stop
        if risk / entry > MAX_STOP_PCT:
            return
        target = entry * (1 + TARGET_PCT)
        rr = (target - entry) / risk
        if rr < MIN_RR:
            return
        shares_risk = int(RISK_USD // risk)
        shares = min(shares_risk, int(MAX_POSITION_USD // entry))
        if shares < 1:
            return
        out.append({
            "ticker": t, "setup": kind, "order": order, "why": why,
            "entry": round(entry, 2), "stop": round(stop, 2), "target": round(target, 2),
            "risk_pct": round(risk / entry * 100, 1), "rr": round(rr, 1),
            "shares": shares, "position_usd": round(shares * entry),
            "risk_usd": round(shares * risk), "capped_by_position_limit": shares < shares_risk,
            "resistance_52w": round(m["high52w"], 2) if entry < m["high52w"] < target else None,
        })

    # 1) Breakout: tight base just under 20-day high, buy-stop above the pivot
    pivot = m["high20"]
    if 0 < (pivot - close) / close <= 0.03 and m["range10_pct"] <= 0.12:
        entry = pivot * 1.002
        stop = max(m["low10"], entry - 2.5 * a) - 0.1 * a
        build("breakout", entry, stop, "buy stop",
              f"база {m['range10_pct']*100:.0f}% за 10 дн. под максимумом 20 дн. {pivot:.2f}")

    # 2) Pullback to EMA20 / SMA50 in an uptrend
    lows3 = d["Low"].tail(3).min()
    for name, ma in (("EMA20", m["ema20"]), ("SMA50", m["sma50"])):
        if lows3 <= ma * 1.01 and close >= ma and 35 <= m["rsi14"] <= 58:
            entry = close
            stop = min(lows3, ma) - 0.5 * a
            build(f"pullback_{name}", entry, stop, "limit",
                  f"откат к {name} {ma:.2f} в восходящем тренде, RSI {m['rsi14']:.0f}")
            break
    return out


# ---------------------------------------------------------------- main
def candles(d: pd.DataFrame, n: int) -> list[list]:
    x = d.tail(n)
    return [[i.strftime("%Y-%m-%d"), round(float(r.Open), 2), round(float(r.High), 2), round(float(r.Low), 2),
             round(float(r.Close), 2), int(r.Volume)] for i, r in x.iterrows()]


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    return d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()


def main() -> int:
    os.makedirs(DATA, exist_ok=True)
    started = datetime.now(timezone.utc)
    watch = read_watchlist()
    uni = load_universe()
    log(f"watchlist {len(watch)}, universe {len(uni)}")

    all_t = sorted(set(watch) | set(uni["ticker"].tolist()) | {"SPY"})
    data = download_daily(all_t)
    log(f"downloaded {len(data)}/{len(all_t)}")
    spy = data.get("SPY")

    info = uni.set_index("ticker").to_dict("index") if len(uni) else {}

    # universe scan
    rows, setups = [], []
    for t in uni["ticker"]:
        d = data.get(t)
        if d is None or len(d) < 60:
            continue
        try:
            m = metrics(d, spy)
        except Exception as e:  # noqa: BLE001
            errors.append(f"metrics {t}: {e}")
            continue
        meta = info.get(t, {})
        row = {"ticker": t, "sector": meta.get("sector", ""), "industry": meta.get("industry", "")}
        row.update({k: rnd(v, 4) for k, v in m.items()})
        rows.append(row)
        if m["close"] >= MIN_PRICE and m["dollar_vol50"] >= MIN_DOLLAR_VOL:
            for s in find_setups(t, d, m):
                s.update({"sector": row["sector"], "industry": row["industry"],
                          "ai_hardware": any(k in str(row["industry"]) for k in AI_HW_INDUSTRIES),
                          "rs_63d": rnd(m["rs_63d"], 3), "vol_ratio": rnd(m["vol_ratio"], 2),
                          "atr_pct": rnd(m["atr_pct"] * 100, 1)})
                setups.append(s)
    scan = pd.DataFrame(rows)
    scan.to_csv(os.path.join(DATA, "scan.csv"), index=False)

    # rank setups by relative strength, check earnings for the best ones
    setups.sort(key=lambda s: (s["rs_63d"] or -9), reverse=True)
    today = datetime.now(timezone.utc).date()
    checked = []
    for s in setups[:60]:
        ed = next_earnings(s["ticker"])
        s["earnings"] = ed
        if ed:
            days = (date.fromisoformat(ed) - today).days
            s["earnings_days"] = days
            s["earnings_ok"] = days > EARNINGS_BUFFER_DAYS or days < 0
        else:
            s["earnings_days"] = None
            s["earnings_ok"] = None  # unknown: verify manually
        checked.append(s)
    good = [s for s in checked if s["earnings_ok"] is not False]
    with open(os.path.join(DATA, "setups.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_utc": started.strftime("%Y-%m-%d %H:%M"), "risk_usd": RISK_USD,
                   "rules": {"target_pct": TARGET_PCT, "min_rr": MIN_RR, "max_stop_pct": MAX_STOP_PCT,
                             "earnings_buffer_days": EARNINGS_BUFFER_DAYS},
                   "total_raw": len(setups), "setups": good[:30],
                   "rejected_earnings": [s["ticker"] for s in checked if s["earnings_ok"] is False]},
                  f, ensure_ascii=False, indent=1)

    # watchlist detail
    pre = premarket_prices([t for t in watch if not t.startswith("^") and "." not in t])
    wl = {}
    for t in watch:
        d = data.get(t)
        if d is None:
            errors.append(f"no data {t}")
            continue
        try:
            m = metrics(d, spy)
            hs, ls = swing_points(d)
            w = weekly(d)
            wl[t] = {
                "metrics": {k: rnd(v, 4) for k, v in m.items()},
                "swing_highs": hs[-6:], "swing_lows": ls[-6:],
                "open_gaps": open_gaps(d),
                "premarket": pre.get(t),
                "earnings": None if t.startswith("^") or t in ("SPY", "QQQ", "IWM", "RSPT", "SMH", "TLT") or t.startswith("XL") or "." in t else next_earnings(t),
                "daily": candles(d, 60),
                "weekly": candles(w, 26),
            }
        except Exception as e:  # noqa: BLE001
            errors.append(f"watch {t}: {e}")
    with open(os.path.join(DATA, "watchlist.json"), "w", encoding="utf-8") as f:
        json.dump(wl, f, ensure_ascii=False, separators=(",", ":"))

    # breadth
    breadth = {}
    if len(scan):
        breadth = {
            "pct_above_sma50": rnd(float((scan["close"] > scan["sma50"]).mean()), 3),
            "pct_above_sma200": rnd(float((scan["close"] > scan["sma200"]).mean()), 3),
            "sector_chg_5d": {k: rnd(float(v), 4) for k, v in scan.groupby("sector")["chg_5d"].median().items()},
        }
    meta = {"generated_utc": started.strftime("%Y-%m-%d %H:%M"),
            "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "universe": len(uni), "downloaded": len(data), "watchlist": len(wl), "setups": len(good),
            "breadth": breadth, "errors": errors[:50]}
    with open(os.path.join(DATA, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    log(json.dumps({k: meta[k] for k in ("universe", "downloaded", "watchlist", "setups")}))
    return 0 if len(data) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
