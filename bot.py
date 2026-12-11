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

# ATR Çarpanları, Rejim Filtresi ve Kasa Yönetimi
ATR_PERIOD = 14
STOP_ATR_MULT = 1.2
TP_ATR_MULT = 1.2
REQUIRE_BULL_REGIME = True  # XU100 > SMA20 ise alış sinyaline izin ver
ACCOUNT_BALANCE = 100000
RISK_PER_TRADE = 0.01
MIN_PROBABILITY = 0.55
WATCHLIST_COUNT = 3
COST_RATE = 0.002
TEST_DAYS = 120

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


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def calculate_atr(df, period=14):
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def prepare_features_and_target(df, index_df):
    data = df.copy()
    data["ATR"] = calculate_atr(data, ATR_PERIOD)
    data["ATR_Pct"] = data["ATR"] / data["Close"]
    data["Range_Pct"] = (data["High"] - data["Low"]) / (data["Close"] + 1e-9)
    data["RSI"] = calculate_rsi(data["Close"], 14)

    data["Ret_1d"] = data["Close"].pct_change(1)
    data["Ret_5d"] = data["Close"].pct_change(5)
    data["Dist_SMA20"] = (data["Close"] / data["Close"].rolling(20).mean()) - 1
    data["Dist_SMA50"] = (data["Close"] / data["Close"].rolling(50).mean()) - 1
    data["Vol_Ratio_20"] = data["Volume"] / (data["Volume"].rolling(20).mean() + 1e-9)
    data["Candle_Pos"] = (data["Close"] - data["Low"]) / ((data["High"] - data["Low"]) + 1e-9)

    idx_close = index_df["Close"]
    idx_sma20 = idx_close.rolling(20).mean()
    idx_bull = (idx_close > idx_sma20).astype(float).reindex(data.index).fillna(0.0)

    idx_ret_1d = idx_close.pct_change(1).reindex(data.index).fillna(0.0)
    idx_trend_20 = ((idx_close / idx_sma20) - 1).reindex(data.index).fillna(0.0)

    data["Idx_Bull"] = idx_bull
    data["Index_Ret_1d"] = idx_ret_1d
    data["Rel_Strength_1d"] = data["Ret_1d"] - idx_ret_1d
    data["Index_Trend_20"] = idx_trend_20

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
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos = min((neg_count / max(pos_count, 1)), 2.0)

    model = lgb.LGBMClassifier(
        n_estimators=140,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    return model


def compute_6m_report_card(panel_df, feature_cols):
    try:
        df_valid = panel_df.dropna(subset=feature_cols + ["Trade_Ret", "Target"]).copy()
        df_valid["Date"] = pd.to_datetime(df_valid["Date"])
        unique_dates = sorted(df_valid["Date"].unique())

        if len(unique_dates) < TEST_DAYS + 60:
            return "📉 *6A Karne:* Yeterli geçmiş veri bulunamadı."

        test_dates = unique_dates[-(TEST_DAYS + 1):-1]
        cutoff_date = test_dates[0]

        train_hist = df_valid[df_valid["Date"] < cutoff_date]
        if len(train_hist) < 500:
            return "📉 *6A Karne:* Eğitim penceresi için yeterli satır yok."

        hist_model = build_model(train_hist[feature_cols], train_hist["Target"])

        daily_returns = []
        wins = 0
        total_trades = 0

        for dt in test_dates:
            day_slice = df_valid[df_valid["Date"] == dt].copy()
            if day_slice.empty:
                continue
            if REQUIRE_BULL_REGIME and float(day_slice["Idx_Bull"].iloc[0]) < 0.5:
                continue

            day_slice["Prob"] = hist_model.predict_proba(day_slice[feature_cols])[:, 1]
            top_day = day_slice.sort_values(by="Prob", ascending=False).head(2)

            day_ret = float(top_day["Trade_Ret"].mean())
            daily_returns.append(day_ret)

            for r in top_day["Trade_Ret"]:
                total_trades += 1
                if r > 0:
                    wins += 1

        if not daily_returns:
            return "📉 *6A Karne:* Rejim filtresi nedeniyle aktif işlem günü oluşmadı."

        eq = np.cumprod(1.0 + np.array(daily_returns))
        total_ret_pct = (eq[-1] - 1.0) * 100.0
        peak = np.maximum.accumulate(eq)
        max_dd_pct = ((eq - peak) / peak).min() * 100.0
        win_rate = (wins / max(total_trades, 1)) * 100.0

        return (
            f"📉 *Son ~6A Model Karnesi ({len(daily_returns)} Aktif Gün, En İyi 2/Gün):*\n"
            f"• İşlem: `{total_trades}` | İsabet: `%{win_rate:.1f}` | Getiri: `%{total_ret_pct:+.1f}` | MaxDD: `%{max_dd_pct:.1f}`"
        )
    except Exception as e:
        print(f"Karne hesaplama hatası: {e}")
        return "📉 *6A Karne:* Hesaplama sırasında uyarı oluştu."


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
        print(f"Telegram hatası: {response.text}")


def format_stock_block(row, risk_tl, is_signal=True):
    symbol = row["Ticker"]
    ref_close = row["Close"]
    atr = row["ATR"]
    prob = row["Prob"] * 100
    sl_dist = STOP_ATR_MULT * atr
    tp_dist = TP_ATR_MULT * atr
    stop_loss = ref_close - sl_dist
    take_profit = ref_close + tp_dist
    max_entry = ref_close + (0.35 * atr)
    suggested_shares = int(risk_tl / sl_dist) if sl_dist > 0 else 0

    tag = "🔹" if is_signal else "👀"
    return (
        f"{tag} *{symbol}* (Skor: `%{prob:.1f}` | RSI: `{row['RSI']:.0f}`)\n"
        f"• Son Kapanış: `{ref_close:.2f} TL` | ATR: `{atr:.2f}`\n"
        f"• Giriş Üst Sınırı: `{max_entry:.2f} TL`\n"
        f"• 🎯 Kar Al: `{take_profit:.2f} TL` (`+{tp_dist/ref_close*100:.1f}%`)\n"
        f"• 🛑 Zarar Durdur: `{stop_loss:.2f} TL` (`-{sl_dist/ref_close*100:.1f}%`)\n"
        f"• ⚖️ Örnek Lot: `{suggested_shares} lot`"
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
        send_telegram_message("⚠️ *BIST Bot Uyarısı:* Veri çekilemedi. Bugün sinyal üretilmedi.")
        return

    index_df = raw_data[INDEX_TICKER].dropna()
    last_bar_dt = index_df.index[-1]
    last_market_date = last_bar_dt.strftime("%Y-%m-%d")

    days_old = (datetime.now().date() - last_bar_dt.date()).days
    stale_note = "\n⚠️ _Not: Son veri 2+ gün eski görünüyor (tatil veya veri gecikmesi olabilir)._" if days_old >= 2 else ""

    idx_close = index_df["Close"]
    idx_sma20 = idx_close.rolling(20).mean()
    is_bull_now = bool(idx_close.iloc[-1] > idx_sma20.iloc[-1])

    feature_cols = [
        "ATR_Pct", "Range_Pct", "RSI", "Ret_1d", "Ret_5d",
        "Dist_SMA20", "Dist_SMA50", "Vol_Ratio_20", "Candle_Pos",
        "Idx_Bull", "Index_Ret_1d", "Rel_Strength_1d", "Index_Trend_20"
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
            print(f"{ticker} hatası: {e}")

    if not panel_frames or not latest_candidates:
        send_telegram_message("⚠️ *BIST Bot Uyarısı:* Yeterli veri oluşturulamadı.")
        return

    panel_df = pd.concat(panel_frames, axis=0)
    report_card_text = compute_6m_report_card(panel_df, feature_cols)

    full_train = panel_df.dropna(subset=feature_cols + ["Target"])
    model = build_model(full_train[feature_cols], full_train["Target"])

    candidates_df = pd.concat(latest_candidates, axis=0).dropna(subset=feature_cols)
    candidates_df["Prob"] = model.predict_proba(candidates_df[feature_cols])[:, 1]
    candidates_df = candidates_df.sort_values(by="Prob", ascending=False)

    top_picks = candidates_df[candidates_df["Prob"] >= MIN_PROBABILITY].head(2)
    watchlist_picks = candidates_df.head(WATCHLIST_COUNT)

    idx_20d = idx_close.pct_change(20).iloc[-1] * 100
    risk_tl = ACCOUNT_BALANCE * RISK_PER_TRADE
    regime_label = "Pozitif (>SMA20)" if is_bull_now else "Zayıf (<SMA20)"

    header = (
        f"📊 *BIST 100 Seans Öncesi Sinyal Raporu*\n"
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
            "🛑 *Rejim Filtresi Aktif: Alış Sinyali Üretilmedi*\n"
            "_XU100 20G ortalamasının altında; yalnızca referans izleme adayları:_\n\n"
            + "\n\n".join(watch_lines)
        )
    elif top_picks.empty:
        watch_lines = [
            format_stock_block(row, risk_tl, is_signal=False)
            for _, row in watchlist_picks.iterrows()
        ]
        body = (
            f"🛡️ *Eşik (`%{MIN_PROBABILITY*100:.0f}`) Geçilmedi — İzleme Listesi*\n"
            "_Bugün tam sinyal çıkmadı; modelin en yüksek skor verdiği adaylar:_\n\n"
            + "\n\n".join(watch_lines)
        )
    else:
        signal_lines = [
            format_stock_block(row, risk_tl, is_signal=True)
            for _, row in top_picks.iterrows()
        ]
        body = "🎯 *Öne Çıkan Sinyaller*\n\n" + "\n\n".join(signal_lines)

    footer = (
        f"\n━━━━━━━━━━━━━━━━━━━━\n"
        f"{report_card_text}{stale_note}\n"
        "⚠️ _Tedbir/VBTS ve 09:55 açılış eşleşmesini kontrol edin. Yatırım tavsiyesi değildir._"
    )
    send_telegram_message(header + body + footer)


if __name__ == "__main__":
    run_daily_scan()
