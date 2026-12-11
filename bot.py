import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb

TICKERS = [
    "THYAO.IS", "TCELL.IS", "DOHOL.IS", "ENKAI.IS", "SASA.IS",
    "VAKBN.IS", "KCHOL.IS", "AKBNK.IS", "ISCTR.IS", "EREGL.IS",
    "BIMAS.IS", "ASELS.IS", "SISE.IS", "SAHOL.IS", "TUPRS.IS"
]
INDEX_TICKER = "XU100.IS"

ATR_PERIOD = 14
STOP_ATR_MULT = 1.0
TP_ATR_MULT = 1.8
ACCOUNT_BALANCE = 100000
RISK_PER_TRADE = 0.01
MIN_PROBABILITY = 0.55

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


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
    data["RSI"] = calculate_rsi(data["Close"], 14)
    data["Ret_1d"] = data["Close"].pct_change(1)
    data["Ret_5d"] = data["Close"].pct_change(5)
    data["Dist_SMA20"] = (data["Close"] / data["Close"].rolling(20).mean()) - 1
    data["Vol_Ratio_20"] = data["Volume"] / (data["Volume"].rolling(20).mean() + 1e-9)
    data["Candle_Pos"] = (data["Close"] - data["Low"]) / ((data["High"] - data["Low"]) + 1e-9)

    idx_ret = index_df["Close"].pct_change(1).reindex(data.index).fillna(0)
    idx_trend = ((index_df["Close"] / index_df["Close"].rolling(20).mean()) - 1).reindex(data.index).fillna(0)
    data["Rel_Strength_1d"] = data["Ret_1d"] - idx_ret
    data["Index_Trend_20"] = idx_trend

    next_open = data["Open"].shift(-1)
    next_high = data["High"].shift(-1)
    next_low = data["Low"].shift(-1)

    target_tp = next_open + (TP_ATR_MULT * data["ATR"])
    target_sl = next_open - (STOP_ATR_MULT * data["ATR"])

    hit_tp = next_high >= target_tp
    hit_sl = next_low <= target_sl

    data["Target"] = np.where(hit_tp & (~hit_sl), 1, 0)
    return data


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


def run_daily_scan():
    raw_data = yf.download(
        TICKERS + [INDEX_TICKER],
        period="2y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False
    )

    if raw_data.empty or INDEX_TICKER not in raw_data:
        send_telegram_message("⚠️ *BIST Bot Uyarısı:* Veri çekilemedi. Bugün sinyal üretilmedi.")
        return

    index_df = raw_data[INDEX_TICKER].dropna()
    last_market_date = index_df.index[-1].strftime("%Y-%m-%d")

    feature_cols = [
        "ATR_Pct", "RSI", "Ret_1d", "Ret_5d", "Dist_SMA20",
        "Vol_Ratio_20", "Candle_Pos", "Rel_Strength_1d", "Index_Trend_20"
    ]

    train_frames = []
    latest_candidates = []

    for ticker in TICKERS:
        try:
            df = raw_data[ticker].dropna()
            if len(df) < 120:
                continue

            avg_tl_volume = (df["Close"] * df["Volume"]).tail(20).mean()
            if avg_tl_volume < 50_000_000:
                continue

            processed = prepare_features_and_target(df, index_df)
            latest_row = processed.iloc[[-1]].copy()
            latest_row["Ticker"] = ticker.replace(".IS", "")
            latest_candidates.append(latest_row)

            train_df = processed.iloc[:-1].dropna(subset=feature_cols + ["Target"])
            train_frames.append(train_df)
        except Exception as e:
            print(f"{ticker} hatası: {e}")

    if not train_frames or not latest_candidates:
        send_telegram_message("⚠️ *BIST Bot Uyarısı:* Yeterli veri oluşturulamadı.")
        return

    full_train = pd.concat(train_frames, axis=0)
    model = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=40,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    model.fit(full_train[feature_cols], full_train["Target"])

    candidates_df = pd.concat(latest_candidates, axis=0).dropna(subset=feature_cols)
    candidates_df["Prob"] = model.predict_proba(candidates_df[feature_cols])[:, 1]
    candidates_df = candidates_df.sort_values(by="Prob", ascending=False)
    top_picks = candidates_df[candidates_df["Prob"] >= MIN_PROBABILITY].head(2)

    header = (
        f"📊 *BIST Seans Öncesi Sinyal Raporu*\n"
        f"📅 Baz Veri Tarihi: `{last_market_date}`\n"
        f"📈 BIST100 20G Trend: `%{index_df['Close'].pct_change(20).iloc[-1]*100:.2f}`\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
    )

    if top_picks.empty:
        body = (
            "🛡️ *Bugün Uygun Sinyal Bulunamadı*\n"
            f"Hiçbir hisse `%{MIN_PROBABILITY*100:.0f}` olasılık eşiğini geçemedi."
        )
    else:
        lines = []
        risk_tl = ACCOUNT_BALANCE * RISK_PER_TRADE
        for _, row in top_picks.iterrows():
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

            lines.append(
                f"🔹 *{symbol}* (Skor: `%{prob:.1f}`)\n"
                f"• Son Kapanış: `{ref_close:.2f} TL` | ATR: `{atr:.2f}`\n"
                f"• Giriş Üst Sınırı: `{max_entry:.2f} TL`\n"
                f"• 🎯 Kar Al: `{take_profit:.2f} TL` (`+{tp_dist/ref_close*100:.1f}%`)\n"
                f"• 🛑 Zarar Durdur: `{stop_loss:.2f} TL` (`-{sl_dist/ref_close*100:.1f}%`)\n"
                f"• ⚖️ Örnek Lot: `{suggested_shares} lot`"
            )
        body = "\n\n".join(lines)

    footer = (
        "\n━━━━━━━━━━━━━━━━━━━━\n"
        "⚠️ _Tedbir/VBTS ve 09:55 açılış eşleşmesini kontrol edin. Yatırım tavsiyesi değildir._"
    )
    send_telegram_message(header + body + footer)


if __name__ == "__main__":
    run_daily_scan()
