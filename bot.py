import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb

# Yedek liste (Dinamik BIST 100 listesi çekilemezse devreye girer)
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

# ATR Çarpanları ve Kasa Yönetimi
ATR_PERIOD = 14
STOP_ATR_MULT = 1.0
TP_ATR_MULT = 1.8
ACCOUNT_BALANCE = 100000
RISK_PER_TRADE = 0.01
MIN_PROBABILITY = 0.55
WATCHLIST_COUNT = 3      # Eşiği geçmese bile raporda gösterilecek en iyi aday sayısı

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")


def get_bist100_tickers():
    """Wikipedia veya halka açık kaynaklardan BIST 100 kodlarını çekmeye çalışır; olmazsa yedek listeyi döner."""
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
        f"{tag} *{symbol}* (Skor: `%{prob:.1f}`)\n"
        f"• Son Kapanış: `{ref_close:.2f} TL` | ATR: `{atr:.2f}`\n"
        f"• Giriş Üst Sınırı: `{max_entry:.2f} TL`\n"
        f"• 🎯 Kar Al: `{take_profit:.2f} TL` (`+{tp_dist/ref_close*100:.1f}%`)\n"
        f"• 🛑 Zarar Durdur: `{stop_loss:.2f} TL` (`-{sl_dist/ref_close*100:.1f}%`)\n"
        f"• ⚖️ Örnek Lot: `{suggested_shares} lot`"
    )


def run_daily_scan():
    tickers = get_bist100_tickers()
    print(f"Taranacak hisse sayısı: {len(tickers)}")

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
    last_market_date = index_df.index[-1].strftime("%Y-%m-%d")

    feature_cols = [
        "ATR_Pct", "RSI", "Ret_1d", "Ret_5d", "Dist_SMA20",
        "Vol_Ratio_20", "Candle_Pos", "Rel_Strength_1d", "Index_Trend_20"
    ]

    train_frames = []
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
    watchlist_picks = candidates_df.head(WATCHLIST_COUNT)

    idx_20d = index_df["Close"].pct_change(20).iloc[-1] * 100
    risk_tl = ACCOUNT_BALANCE * RISK_PER_TRADE

    header = (
        f"📊 *BIST 100 Seans Öncesi Sinyal Raporu*\n"
        f"📅 Baz Veri Tarihi: `{last_market_date}`\n"
        f"📈 BIST100 20G Trend: `%{idx_20d:.2f}` | Taranan: `{len(candidates_df)}`\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
    )

    if top_picks.empty:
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
        "\n━━━━━━━━━━━━━━━━━━━━\n"
        "⚠️ _Tedbir/VBTS ve 09:55 açılış eşleşmesini kontrol edin. Yatırım tavsiyesi değildir._"
    )
    send_telegram_message(header + body + footer)


if __name__ == "__main__":
    run_daily_scan()
