import os
import json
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

# En iyi dengeli sayısal çekirdek (0.8x TP / 1.2x SL)
ATR_PERIOD = 14
STOP_ATR_MULT = 1.2
TP_ATR_MULT = 0.8
REQUIRE_BULL_REGIME = True
ACCOUNT_BALANCE = 100000
RISK_PER_TRADE = 0.01
MIN_PROBABILITY = 0.52
WATCHLIST_COUNT = 3
COST_RATE = 0.002
TEST_DAYS = 120

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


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


def prepare_features_and_target(df, index_df):
    data = df.copy()
    data["ATR"] = calculate_atr(data, ATR_PERIOD)
    data["ATR_Pct"] = data["ATR"] / (data["Close"] + 1e-9)

    data["Ret_1d"] = data["Close"].pct_change(1)
    data["Ret_5d"] = data["Close"].pct_change(5)
    data["Dist_SMA20"] = (data["Close"] / (data["Close"].rolling(20).mean() + 1e-9)) - 1
    data["Vol_Ratio_20"] = data["Volume"] / (data["Volume"].rolling(20).mean() + 1e-9)
    data["Candle_Pos"] = (data["Close"] - data["Low"]) / ((data["High"] - data["Low"]) + 1e-9)

    data["Quality_Setup"] = ((data["Ret_1d"] > 0) & (data["Vol_Ratio_20"] > 1.15)).astype(float)

    idx_close = index_df["Close"]
    idx_sma20 = idx_close.rolling(20).mean()
    data["Idx_Bull"] = (idx_close > idx_sma20).astype(float).reindex(data.index).fillna(0.0)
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

            qualified = day_slice[day_slice["Quality_Setup"] > 0.5]
            pool = qualified if not qualified.empty else day_slice

            pool = pool.copy()
            pool["Prob"] = hist_model.predict_proba(pool[feature_cols])[:, 1]
            top_day = pool.sort_values(by="Prob", ascending=False).head(2)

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
            f"📉 *Son ~6A Karne [Sade TP 0.8x / SL 1.2x] ({len(daily_returns)} Gün):*\n"
            f"• İşlem: `{total_trades}` | İsabet: `%{win_rate:.1f}` | Getiri: `%{total_ret_pct:+.1f}` | MaxDD: `%{max_dd_pct:.1f}`"
        )
    except Exception as e:
        print(f"Karne hesaplama hatası: {e}")
        return "📉 *6A Karne:* Hesaplama sırasında uyarı oluştu."


# --- FON KOMİTESİ AJANLARI (ANALİST + RİSK + FON MÜDÜRÜ) ---

def _compact_candidates_payload(candidates_df):
    rows = []
    for _, r in candidates_df.head(3).iterrows():
        atr_pct = (float(r["ATR"]) / (float(r["Close"]) + 1e-9)) * 100.0
        rows.append({
            "hisse": r["Ticker"],
            "skor_pct": round(float(r["Prob"]) * 100.0, 1),
            "hacim_x": round(float(r["Vol_Ratio_20"]), 2),
            "atr_pct": round(atr_pct, 2),
            "ret_1d_pct": round(float(r["Ret_1d"]) * 100.0, 2)
        })
    return rows


def call_groq_analyst(context_dict):
    if not GROQ_API_KEY:
        return None
    models = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    system_prompt = (
        "Sen bir BIST 100 piyasa analistisin. Yalnızca Türkçe ve en fazla 2 kısa cümleyle "
        "endeks rejimi ile öne çıkan adayların momentum/hacim görünümünü özetle. Kesin yatırım tavsiyesi verme."
    )
    for model_name in models:
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(context_dict, ensure_ascii=False)}
                    ],
                    "temperature": 0.2,
                    "max_tokens": 140
                },
                timeout=15
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"].strip()
                if content:
                    return content
            else:
                print(f"Groq ({model_name}) durum {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"Analist ajanı ({model_name}) hatası: {e}")
    return "Yanıt alınamadı (kota/model kontrolü gerekli)."


def call_openrouter_risk_auditor(context_dict):
    if not OPENROUTER_API_KEY:
        return None
    models = ["meta-llama/llama-3.3-70b-instruct:free", "mistralai/mistral-7b-instruct:free"]
    system_prompt = (
        "Sen bir BIST risk denetçisisin. Seçilen hisseler için oynaklık, açılış boşluğu (gap), "
        "tedbir/VBTS ve KAP haber hassasiyetine dair Türkçe ve en fazla 2 kısa cümlelik risk uyarısı yaz."
    )
    for model_name in models:
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://github.com/bist-signal-bot",
                    "X-Title": "BIST Signal Fund Committee"
                },
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(context_dict, ensure_ascii=False)}
                    ],
                    "temperature": 0.2,
                    "max_tokens": 140
                },
                timeout=15
            )
            if resp.status_code == 200:
                content = resp.json()["choices"][0]["message"]["content"].strip()
                if content:
                    return content
            else:
                print(f"OpenRouter ({model_name}) durum {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"Risk ajanı ({model_name}) hatası: {e}")
    return "Yanıt alınamadı (kota/model kontrolü gerekli)."


def call_gemini_fund_manager(context_dict, analyst_note, risk_note):
    if not GEMINI_API_KEY:
        return None
    models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]
    prompt = (
        "Sen bir fon müdürüsün. Aşağıdaki sayısal piyasa verisini, Analist notunu ve Risk notunu "
        "değerlendirip Türkçe olarak tek bir kısa paragrafta (maksimum 2-3 cümle) "
        "'DURUŞ: TEMKİNLİ / İZLEME / SEÇİCİ' etiketiyle günün operasyonel özetini yaz. "
        "Kesin al/sat tavsiyesi verme.\n\n"
        f"Veri: {json.dumps(context_dict, ensure_ascii=False)}\n"
        f"Analist Notu: {analyst_note or 'Yok'}\n"
        f"Risk Notu: {risk_note or 'Yok'}"
    )
    for model_name in models:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
            resp = requests.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.25, "maxOutputTokens": 180}
                },
                timeout=15
            )
            if resp.status_code == 200:
                data = resp.json()
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                text = "".join(p.get("text", "") for p in parts).strip()
                if text:
                    return text
            else:
                print(f"Gemini ({model_name}) durum {resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"Fon Müdürü ajanı ({model_name}) hatası: {e}")
    return "Yanıt alınamadı (kota/anahtar kontrolü gerekli)."


def run_fund_committee(last_market_date, idx_20d, is_bull_now, candidates_df, report_card_text):
    context_dict = {
        "tarih": last_market_date,
        "xu100_20g_pct": round(float(idx_20d), 2),
        "rejim": "Pozitif (>SMA20)" if is_bull_now else "Zayıf (<SMA20)",
        "adaylar": _compact_candidates_payload(candidates_df),
        "karne_ozeti": report_card_text
    }

    analyst_note = call_groq_analyst(context_dict)
    risk_note = call_openrouter_risk_auditor(context_dict)
    manager_note = call_gemini_fund_manager(context_dict, analyst_note, risk_note)

    lines = []
    if analyst_note:
        lines.append(f"🧠 *Analist:* {analyst_note}")
    if risk_note:
        lines.append(f"🛡️ *Risk:* {risk_note}")
    if manager_note:
        lines.append(f"👔 *Fon Müdürü:* {manager_note}")

    if not lines:
        return ""

    return "\n*🏢 Fon Komitesi Görüşü*\n" + "\n".join(lines)


# --- TELEGRAM VE ANA TARAMA ---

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
        f"{tag} *{symbol}* (Skor: `%{prob:.1f}` | HacimX: `{row['Vol_Ratio_20']:.2f}`)\n"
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
        "ATR_Pct", "Ret_1d", "Ret_5d", "Dist_SMA20",
        "Vol_Ratio_20", "Candle_Pos", "Quality_Setup",
        "Idx_Bull", "Rel_Strength_1d"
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

    committee_block = run_fund_committee(
        last_market_date=last_market_date,
        idx_20d=idx_20d,
        is_bull_now=is_bull_now,
        candidates_df=candidates_df,
        report_card_text=report_card_text
    )

    footer = (
        f"\n━━━━━━━━━━━━━━━━━━━━\n"
        f"{report_card_text}"
        f"{committee_block}"
        f"{stale_note}\n"
        "⚠️ _Tedbir/VBTS ve 09:55 açılış eşleşmesini kontrol edin. Yatırım tavsiyesi değildir._"
    )
    send_telegram_message(header + body + footer)


if __name__ == "__main__":
    run_daily_scan()
