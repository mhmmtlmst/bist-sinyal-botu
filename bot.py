import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
from datetime import datetime

FALLBACK_BIST100 = [
    "AEFES.IS", "AGHOL.IS", "AHGAZ.IS", "AKBNK.IS", "AKSA.IS", "AKSEN.IS",
    "ALARK.IS", "ALFAS.IS", "ALTNY.IS", "ANSGR.IS", "ARCLK.IS", "ARDYZ.IS",
    "ASELS.IS", "ASTOR.IS", "BERA.IS", "BFREN.IS", "BIMAS.IS", "BINHO.IS",
    "BRSAN.IS", "BRYAT.IS", "BSOKE.IS", "BTCIM.IS", "CANTE.IS", "CCOLA.IS",
    "CIMSA.IS", "CWENE.IS", "DOAS.IS", "DOHOL.IS", "EGEEN.IS", "EKGYO.IS",
    "ENERY.IS", "ENJSA.IS", "ENKAI.IS", "EREGL.IS", "EUPWR.IS", "FROTO.IS",
    "GARAN.IS", "GESAN.IS", "GOLTS.IS", "GUBRF.IS", "HALKB.IS", "HEKTS.IS",
    "ISCTR.IS", "ISGYO.IS", "ISMEN.IS", "KCAER.IS", "KCHOL.IS", "KLSER.IS",
    "KONTR.IS", "KONYA.IS", "KOZAA.IS", "KOZAL.IS", "KRDMD.IS", "KTLEV.IS",
    "LMKDC.IS", "MAVI.IS", "MGROS.IS", "MIATK.IS", "MPARK.IS", "ODAS.IS",
    "OTKAR.IS", "OYAKC.IS", "PASEU.IS", "PATEK.IS", "PETKM.IS", "PGSUS.IS",
    "REEDR.IS", "SAHOL.IS", "SASA.IS", "SDTTR.IS", "SISE.IS", "SKBNK.IS",
    "SMRTG.IS", "SOKM.IS", "TABGD.IS", "TAVHL.IS", "TCELL.IS", "THYAO.IS",
    "TKFEN.IS", "TOASO.IS", "TSKB.IS", "TTKOM.IS", "TTRAK.IS", "TUPRS.IS",
    "TURSG.IS", "ULKER.IS", "VAKBN.IS", "VESBE.IS", "VESTL.IS", "YEOTK.IS",
    "YKBNK.IS", "YYLGD.IS", "ZOREN.IS"
]
INDEX_TICKER = "XU100.IS"

# Sayısal Çekirdek ve Rejim Parametreleri
ATR_PERIOD = 14
STOP_ATR_MULT = 1.0
TP_ATR_MULT = 1.2
REQUIRE_BULL_REGIME = True
REQUIRE_SMA20_SLOPE = True
SMA20_SLOPE_LOOKBACK = 5
MAX_ATR_PCT = 0.08
ACCOUNT_BALANCE = 100000
RISK_PER_TRADE = 0.01
MIN_PROBABILITY = 0.56
WATCHLIST_COUNT = 3
COST_RATE = 0.002
TEST_DAYS = 240

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def get_bist100_tickers():
    try:
        url = "https://en.wikipedia.org/wiki/BIST_100"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            tables = pd.read_html(resp.text)
            codes = set()
            for tbl in tables:
                for col in tbl.columns:
                    col_str = str(col).lower()
                    if any(k in col_str for k in ["ticker", "symbol", "code", "bist"]):
                        for val in tbl[col].dropna().astype(str):
                            clean = val.strip().upper().replace(".IS", "")
                            if 3 <= len(clean) <= 6 and clean.isalpha():
                                codes.add(f"{clean}.IS")
            if len(codes) >= 50:
                return sorted(list(codes))
    except Exception as e:
        print(f"Dinamik BIST100 listesi alınamadı, yedek liste kullanılıyor: {e}")
    return FALLBACK_BIST100


def calculate_atr(df, period=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def build_regime_series(idx_close):
    idx_sma20 = idx_close.rolling(20).mean()
    cond = idx_close > idx_sma20
    if REQUIRE_SMA20_SLOPE:
        sma20_slope_ok = idx_sma20 > idx_sma20.shift(SMA20_SLOPE_LOOKBACK)
        cond = cond & sma20_slope_ok
    return cond, idx_sma20


def is_regime_favorable(idx_close):
    if not REQUIRE_BULL_REGIME:
        return True
    regime_series, _ = build_regime_series(idx_close)
    val = regime_series.iloc[-1]
    return bool(val) if not pd.isna(val) else False


def prepare_features_and_target(df, index_df):
    data = df.copy()
    data["ATR"] = calculate_atr(data, ATR_PERIOD)
    data["ATR_Pct"] = data["ATR"] / (data["Close"] + 1e-9)

    data["Ret_1d"] = data["Close"].pct_change(1)
    data["Ret_5d"] = data["Close"].pct_change(5)
    data["Dist_SMA20"] = (data["Close"] / (data["Close"].rolling(20).mean() + 1e-9)) - 1
    data["Vol_Ratio_20"] = data["Volume"] / (data["Volume"].rolling(20).mean() + 1e-9)
    data["Candle_Pos"] = (data["Close"] - data["Low"]) / ((data["High"] - data["Low"]) + 1e-9)

    data["Quality_Setup"] = (
        (data["Ret_1d"] > 0) &
        (data["Vol_Ratio_20"] > 1.15) &
        (data["ATR_Pct"] <= MAX_ATR_PCT)
    ).astype(float)

    idx_close = index_df["Close"]
    regime_series, _ = build_regime_series(idx_close)
    data["Idx_Bull"] = regime_series.astype(float).reindex(data.index).fillna(0.0)
    idx_ret_1d = idx_close.pct_change(1).reindex(data.index).fillna(0.0)
    data["Rel_Strength_1d"] = data["Ret_1d"] - idx_ret_1d

    next_open = data["Open"].shift(-1)
    next_high = data["High"].shift(-1)
    next_low = data["Low"].shift(-1)
    next_close = data["Close"].shift(-1)

    target_tp = next_open + (TP_ATR_MULT * data["ATR"])
    target_sl = next_open - (STOP_ATR_MULT * data["ATR"])

    hit_tp = next_high >= target_tp
    hit_sl = next_low <= target_sl

    data["Target"] = np.where(hit_tp & (~hit_sl), 1, 0)

    tp_ret = (target_tp - next_open) / (next_open + 1e-9)
    sl_ret = (target_sl - next_open) / (next_open + 1e-9)
    close_ret = (next_close - next_open) / (next_open + 1e-9)

    data["Trade_Ret"] = np.where(
        hit_sl, sl_ret,
        np.where(hit_tp, tp_ret, close_ret)
    ) - COST_RATE
    return data


def build_model(X_train, y_train):
    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.03,
        num_leaves=12,
        max_depth=3,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    return model


def max_consecutive_losses(trade_returns):
    streak = 0
    max_streak = 0
    for r in trade_returns:
        if r <= 0:
            streak += 1
            if streak > max_streak:
                max_streak = streak
        else:
            streak = 0
    return max_streak


def compute_report_card(panel_df, feature_cols):
    try:
        df_valid = panel_df.dropna(subset=feature_cols + ["Trade_Ret", "Target"]).copy()
        df_valid["Date"] = pd.to_datetime(df_valid["Date"])
        unique_dates = sorted(df_valid["Date"].unique())

        if len(unique_dates) < TEST_DAYS + 60:
            return "📉 *Karne:* Yeterli geçmiş veri bulunamadı."

        test_dates = unique_dates[-(TEST_DAYS + 1):-1]
        cutoff_date = test_dates[0]

        train_hist = df_valid[df_valid["Date"] < cutoff_date]
        if len(train_hist) < 500:
            return "📉 *Karne:* Eğitim penceresi için yeterli satır yok."

        hist_model = build_model(train_hist[feature_cols], train_hist["Target"])

        daily_returns = []
        all_trade_rets = []
        wins = 0

        for dt in test_dates:
            day_slice = df_valid[df_valid["Date"] == dt].copy()
            if day_slice.empty:
                continue
            if REQUIRE_BULL_REGIME and float(day_slice["Idx_Bull"].iloc[0]) < 0.5:
                continue

            qualified = day_slice[day_slice["Quality_Setup"] > 0.5]
            pool = qualified if not qualified.empty else day_slice

            pool = pool.copy()
            pool["Prob"] = hist_model.predict_proba(pool[feature_cols])[:, 1]
            top_day = pool.sort_values(by="Prob", ascending=False).head(2)

            day_ret = float(top_day["Trade_Ret"].mean())
            daily_returns.append(day_ret)

            for r in top_day["Trade_Ret"]:
                r_val = float(r)
                all_trade_rets.append(r_val)
                if r_val > 0:
                    wins += 1

        if not daily_returns:
            return f"📉 *{TEST_DAYS}G Karne:* Rejim filtresi nedeniyle aktif işlem günü oluşmadı."

        total_trades = len(all_trade_rets)
        eq = np.cumprod(1.0 + np.array(daily_returns))
        total_ret_pct = (eq[-1] - 1.0) * 100.0
        peak = np.maximum.accumulate(eq)
        max_dd_pct = ((eq - peak) / peak).min() * 100.0
        win_rate = (wins / max(total_trades, 1)) * 100.0
        exp_pct = (np.mean(all_trade_rets) * 100.0) if all_trade_rets else 0.0
        max_loss_streak = max_consecutive_losses
