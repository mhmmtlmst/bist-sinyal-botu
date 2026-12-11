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

# Sayisal Cekirdek: Kademeli TP1/TP2 + SL + SMA20 Trend Takibi + 1d/1wk Rejim
ATR_PERIOD = 14
SL_ATR_MULT = 1.5
TP1_ATR_MULT = 2.0
TP2_ATR_MULT = 4.0
TP1_SIZE_FRAC = 0.50
TP2_SIZE_FRAC = 0.25  # Kalan %25 pay SMA20 altinda kapanisa kadar tasinir
MOVE_STOP_TO_BE_ON_TP1 = True

REQUIRE_BULL_REGIME = True
REQUIRE_SMA20_SLOPE = True
SMA20_SLOPE_LOOKBACK = 5
REQUIRE_WEEKLY_TREND = True
WEEKLY_SMA_PERIOD = 10
EXIT_BELOW_SMA20 = True
MAX_ATR_PCT = 0.08
MAX_RET_5D = 0.25
MAX_DIST_SMA20 = 0.20
ACCOUNT_BALANCE = 100000
RISK_PER_TRADE = 0.01
MIN_PROBABILITY = 0.55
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
        print(f"Dinamik BIST100 listesi alinamadi, yedek liste kullaniliyor: {e}")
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

    if REQUIRE_WEEKLY_TREND:
        weekly_close = idx_close.resample("W-FRI").last().dropna()
        weekly_sma = weekly_close.rolling(WEEKLY_SMA_PERIOD).mean()
        weekly_bull = (weekly_close > weekly_sma).reindex(idx_close.index, method="ffill").fillna(False)
        cond = cond & weekly_bull

    return cond, idx_sma20


def is_regime_favorable(idx_close):
    if not REQUIRE_BULL_REGIME:
        return True
    regime_series, _ = build_regime_series(idx_close)
    val = regime_series.iloc[-1]
    return bool(val) if not pd.isna(val) else False


def simulate_scaled_tp_sl_returns(opens, highs, lows, closes, sma20s, atrs, cost_rate):
    n = len(opens)
    trade_rets = np.full(n, np.nan, dtype=float)
    targets = np.zeros(n, dtype=int)

    valid_closes = closes[~np.isnan(closes)]
    if len(valid_closes) == 0:
        return trade_rets, targets
    final_close = float(valid_closes[-1])

    tp1_frac = float(np.clip(TP1_SIZE_FRAC, 0.0, 1.0))
    tp2_frac = float(np.clip(TP2_SIZE_FRAC, 0.0, 1.0 - tp1_frac))
    rem_frac_init = max(0.0, 1.0 - tp1_frac - tp2_frac)

    for i in range(n - 1):
        entry = opens[i + 1]
        atr = atrs[i]
        if np.isnan(entry) or np.isnan(atr) or entry <= 0 or atr <= 0:
            continue

        sl_price = entry - (SL_ATR_MULT * atr)
        tp1_price = entry + (TP1_ATR_MULT * atr)
        tp2_price = entry + (TP2_ATR_MULT * atr)

        rem_pos = 1.0
        realized_pnl_sum = 0.0
        tp1_hit = False
        tp2_hit = False
        closed_all = False

        for j in range(i + 1, n):
            h = highs[j]
            l = lows[j]
            c = closes[j]
            s = sma20s[j]
            if np.isnan(h) or np.isnan(l) or np.isnan(c):
                continue

            active_stop = entry if (MOVE_STOP_TO_BE_ON_TP1 and tp1_hit) else sl_price

            # Oncelik 1: Stop seviyesi
            if l <= active_stop:
                leg_ret = ((active_stop - entry) / entry) - cost_rate
                realized_pnl_sum += rem_pos * leg_ret
                rem_pos = 0.0
                closed_all = True
                break

            # Oncelik 2: Kademeli TP1
            if (not tp1_hit) and tp1_frac > 0.0 and h >= tp1_price:
                leg_size = min(tp1_frac, rem_pos)
                leg_ret = ((tp1_price - entry) / entry) - cost_rate
                realized_pnl_sum += leg_size * leg_ret
                rem_pos = max(0.0, rem_pos - leg_size)
                tp1_hit = True
                if rem_pos <= 1e-9:
                    closed_all = True
                    break

            # Oncelik 3: Kademeli TP2
            if (not tp2_hit) and tp2_frac > 0.0 and h >= tp2_price:
                leg_size = min(tp2_frac, rem_pos)
                leg_ret = ((tp2_price - entry) / entry) - cost_rate
                realized_pnl_sum += leg_size * leg_ret
                rem_pos = max(0.0, rem_pos - leg_size)
                tp2_hit = True
                if rem_pos <= 1e-9:
                    closed_all = True
                    break

            # Oncelik 4: SMA20 altinda kapanis ile kalan kismi kapatma
            if EXIT_BELOW_SMA20 and (not np.isnan(s)) and (c < s) and rem_pos > 1e-9:
                leg_ret = ((c - entry) / entry) - cost_rate
                realized_pnl_sum += rem_pos * leg_ret
                rem_pos = 0.0
                closed_all = True
                break

        if (not closed_all) and rem_pos > 1e-9:
            leg_ret = ((final_close - entry) / entry) - cost_rate
            realized_pnl_sum += rem_pos * leg_ret

        trade_rets[i] = realized_pnl_sum
        targets[i] = 1 if realized_pnl_sum > 0 else 0

    return trade_rets, targets


def prepare_features_and_target(df, index_df):
    data = df.copy()
    data["ATR"] = calculate_atr(data, ATR_PERIOD)
    data["ATR_Pct"] = data["ATR"] / (data["Close"] + 1e-9)

    data["Ret_1d"] = data["Close"].pct_change(1)
    data["Ret_5d"] = data["Close"].pct_change(5)
    data["Ret_10d"] = data["Close"].pct_change(10)

    sma20 = data["Close"].rolling(20).mean()
    sma50 = data["Close"].rolling(50).mean()
    data["SMA20"] = sma20
    data["Dist_SMA20"] = (data["Close"] / (sma20 + 1e-9)) - 1
    data["Dist_SMA50"] = (data["Close"] / (sma50 + 1e-9)) - 1

    data["Vol_Ratio_20"] = data["Volume"] / (data["Volume"].rolling(20).mean() + 1e-9)
    data["Candle_Pos"] = (data["Close"] - data["Low"]) / ((data["High"] - data["Low"]) + 1e-9)

    data["Quality_Setup"] = (
        (data["Ret_5d"] > 0) &
        (data["Ret_5d"] <= MAX_RET_5D) &
        (data["Dist_SMA20"] > 0) &
        (data["Dist_SMA20"] <= MAX_DIST_SMA20) &
        (data["Vol_Ratio_20"] > 1.10) &
        (data["ATR_Pct"] <= MAX_ATR_PCT)
    ).astype(float)

    idx_close = index_df["Close"]
    regime_series, _ = build_regime_series(idx_close)
    data["Idx_Bull"] = regime_series.astype(float).reindex(data.index).fillna(0.0)

    idx_ret_5d = idx_close.pct_change(5).reindex(data.index).fillna(0.0)
    data["Rel_Strength_5d"] = data["Ret_5d"] - idx_ret_5d

    trade_rets, targets = simulate_scaled_tp_sl_returns(
        opens=data["Open"].to_numpy(dtype=float),
        highs=data["High"].to_numpy(dtype=float),
        lows=data["Low"].to_numpy(dtype=float),
        closes=data["Close"].to_numpy(dtype=float),
        sma20s=data["SMA20"].to_numpy(dtype=float),
        atrs=data["ATR"].to_numpy(dtype=float),
        cost_rate=COST_RATE
    )

    data["Trade_Ret"] = trade_rets
    data["Target"] = targets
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
            return "📉 *Karne:* Yeterli gecmis veri bulunamadi."

        test_dates = unique_dates[-(TEST_DAYS + 1):-1]
        cutoff_date = test_dates[0]

        train_hist = df_valid[df_valid["Date"] < cutoff_date]
        if len(train_hist) < 500:
            return "📉 *Karne:* Egitim penceresi icin yeterli satir yok."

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
            if qualified.empty:
                continue

            pool = qualified.copy()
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
            return f"📉 *{TEST_DAYS}G Karne:* Filtre kosullarini saglayan aktif islem gunu olusmadi."

        total_trades = len(all_trade_rets)
        eq = np.cumprod(1.0 + np.array(daily_returns))
        total_ret_pct = (eq[-1] - 1.0) * 100.0
        peak = np.maximum.accumulate(eq)
        max_dd_pct = ((eq - peak) / peak).min() * 100.0
        win_rate = (wins / max(total_trades, 1)) * 100.0
        exp_pct = (np.mean(all_trade_rets) * 100.0) if all_trade_rets else 0.0
        max_loss_streak = max_consecutive_losses(all_trade_rets)

        return (
            f"📉 *{TEST_DAYS}G Karne [Kademeli TP + {SL_ATR_MULT:.1f}xSL] ({len(daily_returns)} Gun):*\n"
            f"• Islem: `{total_trades}` | Isabet: `%{win_rate:.1f}` | Getiri: `%{total_ret_pct:+.1f}` | MaxDD: `%{max_dd_pct:.1f}`\n"
            f"• Ort. Islem (Exp): `%{exp_pct:+.2f}` | Maks. Ardisik Zarar: `{max_loss_streak}`"
        )
    except Exception as e:
        print(f"Karne hesaplama hatasi: {e}")
        return "📉 *Karne:* Hesaplama sirasinda uyari olustu."


def send_telegram_message(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secret eksik.")
        print(text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "Markdown"
    }
    response = requests.post(url, json=payload, timeout=15)
    if response.status_code != 200:
        print(f"Telegram hatasi: {response.text}")


def format_stock_block(row, risk_tl, is_signal=True):
    symbol = row["Ticker"]
    ref_close = row["Close"]
    atr = row["ATR"]
    sma20 = row["SMA20"]
    prob = row["Prob"] * 100

    max_entry = ref_close + (0.35 * atr)
    sl_price = ref_close - (SL_ATR_MULT * atr)
    tp1_price = ref_close + (TP1_ATR_MULT * atr)
    tp2_price = ref_close + (TP2_ATR_MULT * atr)

    sl_dist = max(SL_ATR_MULT * atr, 1e-6)
    suggested_shares = int(risk_tl / sl_dist) if atr > 0 else 0

    tag = "🔹" if is_signal else "👀"
    return (
        f"{tag} *{symbol}* (Skor: `%{prob:.1f}` | HacimX: `{row['Vol_Ratio_20']:.2f}` | 5G: `%{row['Ret_5d']*100:+.1f}`)\n"
        f"• Son Kapanis: `{ref_close:.2f} TL` | ATR: `{atr:.2f}`\n"
        f"• Giris Ust Siniri: `{max_entry:.2f} TL`\n"
        f"• 🎯 Kademeli TP: `TP1 {tp1_price:.2f} TL (%{int(TP1_SIZE_FRAC*100)})` / `TP2 {tp2_price:.2f} TL (%{int(TP2_SIZE_FRAC*100)})`\n"
        f"• 🛑 SL: `{sl_price:.2f} TL` (`{SL_ATR_MULT:.1f}x ATR`) | Kalan Trend: `SMA20 ({sma20:.2f} TL)`\n"
        f"• ⚖️ Ornek Lot ({SL_ATR_MULT:.1f}x ATR bazli): `{suggested_shares} lot`"
    )


def run_daily_scan():
    tickers = get_bist100_tickers()
    raw_data = yf.download(
        tickers + [INDEX_TICKER],
        period="2y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=False,
        progress=False
    )

    if raw_data.empty or INDEX_TICKER not in raw_data:
        send_telegram_message("⚠️ *BIST Bot Uyarisi:* Veri cekilemedi. Bugun sinyal uretilmedi.")
        return

    index_df = raw_data[INDEX_TICKER].dropna()
    last_bar_dt = index_df.index[-1]
    last_market_date = last_bar_dt.strftime("%Y-%m-%d")

    days_old = (datetime.now().date() - last_bar_dt.date()).days
    stale_note = "\n⚠️ _Not: Son veri 2+ gun eski gorunuyor (tatil veya veri gecikmesi olabilir)._" if days_old >= 2 else ""

    idx_close = index_df["Close"]
    is_bull_now = is_regime_favorable(idx_close)

    feature_cols = [
        "ATR_Pct", "Ret_1d", "Ret_5d", "Ret_10d",
        "Dist_SMA20", "Dist_SMA50", "Vol_Ratio_20",
        "Candle_Pos", "Quality_Setup", "Idx_Bull",
        "Rel_Strength_5d"
    ]

    panel_frames = []
    latest_candidates = []

    for ticker in tickers:
        try:
            if ticker not in raw_data:
                continue
            df = raw_data[ticker].dropna()
            if len(df) < 120:
                continue

            avg_tl_volume = (df["Close"] * df["Volume"]).tail(20).mean()
            if avg_tl_volume < 50_000_000:
                continue

            processed = prepare_features_and_target(df, index_df)
            symbol = ticker.replace(".IS", "")

            latest_row = processed.iloc[[-1]].copy()
            latest_row["Ticker"] = symbol
            latest_candidates.append(latest_row)

            hist_df = processed.iloc[:-1].copy()
            hist_df["Ticker"] = symbol
            hist_df["Date"] = hist_df.index
            panel_frames.append(hist_df)
        except Exception as e:
            print(f"{ticker} hatasi: {e}")

    if not panel_frames or not latest_candidates:
        send_telegram_message("⚠️ *BIST Bot Uyarisi:* Yeterli veri olusturulamadi.")
        return

    panel_df = pd.concat(panel_frames, axis=0)
    report_card_text = compute_report_card(panel_df, feature_cols)

    full_train = panel_df.dropna(subset=feature_cols + ["Target"])
    model = build_model(full_train[feature_cols], full_train["Target"])

    candidates_df = pd.concat(latest_candidates, axis=0).dropna(subset=feature_cols)
    candidates_df["Prob"] = model.predict_proba(candidates_df[feature_cols])[:, 1]
    candidates_df = candidates_df.sort_values(by="Prob", ascending=False)

    qualified_candidates = candidates_df[candidates_df["Quality_Setup"] > 0.5]
    signal_pool = qualified_candidates if not qualified_candidates.empty else candidates_df

    top_picks = signal_pool[signal_pool["Prob"] >= MIN_PROBABILITY].head(2)
    watchlist_picks = signal_pool.head(WATCHLIST_COUNT)

    idx_20d = idx_close.pct_change(20).iloc[-1] * 100
    risk_tl = ACCOUNT_BALANCE * RISK_PER_TRADE
    regime_label = "Pozitif 1d+1wk Rejim" if is_bull_now else "Zayif/Rejim Disi"

    header = (
        f"📊 *BIST 100 Seans Oncesi Sinyal Raporu*\n"
        f"📅 Baz Veri Tarihi: `{last_market_date}`\n"
        f"📈 BIST100: `%{idx_20d:.2f}` ({regime_label}) | Taranan: `{len(candidates_df)}`\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
    )

    if REQUIRE_BULL_REGIME and not is_bull_now:
        watch_lines = [
            format_stock_block(row, risk_tl, is_signal=False)
            for _, row in watchlist_picks.iterrows()
        ]
        body = (
            "🛑 *Rejim Filtresi Aktif: Alis Sinyali Uretilmedi*\n"
            "_XU100 1d + 1wk trend kosulunu saglamiyor; yalnizca referans izleme adaylari:_\n\n"
            + "\n\n".join(watch_lines)
        )
    elif top_picks.empty:
        watch_lines = [
            format_stock_block(row, risk_tl, is_signal=False)
            for _, row in watchlist_picks.iterrows()
        ]
        body = (
            f"🛡️ *Esik (`%{MIN_PROBABILITY*100:.0f}`) Gecilmedi — Izleme Listesi*\n"
            "_Bugun tam sinyal cikmadi; modelin en yuksek skor verdigi adaylar:_\n\n"
            + "\n\n".join(watch_lines)
        )
    else:
        signal_lines = [
            format_stock_block(row, risk_tl, is_signal=True)
            for _, row in top_picks.iterrows()
        ]
        body = "🎯 *One Cikan Sinyaller*\n\n" + "\n\n".join(signal_lines)

    footer = (
        f"\n━━━━━━━━━━━━━━━━━━━━\n"
        f"{report_card_text}{stale_note}\n"
        "⚠️ _Tedbir/VBTS ve 09:55 acilis eslesmesini kontrol edin. Yatirim tavsiyesi degildir._"
    )
    send_telegram_message(header + body + footer)


if __name__ == "__main__":
    run_daily_scan()
