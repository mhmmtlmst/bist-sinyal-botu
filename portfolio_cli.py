import sys
import json
from datetime import datetime

STATE_FILE = "portfolio_state.json"
DEFAULT_INITIAL_BALANCE = 30000.0
DEFAULT_COST_RATE = 0.002


def load_state():
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            state = json.load(f)
    except FileNotFoundError:
        state = {
            "initial_balance": DEFAULT_INITIAL_BALANCE,
            "open_positions": [],
            "closed_trades": [],
        }

    state.setdefault("initial_balance", DEFAULT_INITIAL_BALANCE)
    state.setdefault("open_positions", [])
    state.setdefault("closed_trades", [])
    return state


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def compute_cash_summary(state):
    initial_balance = float(state.get("initial_balance", DEFAULT_INITIAL_BALANCE))
    open_positions = state.get("open_positions", [])
    closed_trades = state.get("closed_trades", [])

    realized_pnl = sum(float(t.get("net_pnl_tl", 0.0)) for t in closed_trades)
    locked_cost = sum(float(p.get("entry_price", 0.0)) * int(p.get("shares", 0)) for p in open_positions)
    total_equity_realized = initial_balance + realized_pnl
    free_cash = total_equity_realized - locked_cost

    return {
        "initial_balance": initial_balance,
        "realized_pnl": realized_pnl,
        "locked_cost": locked_cost,
        "total_equity_realized": total_equity_realized,
        "free_cash": free_cash,
    }


def record_buy(ticker, price, shares, stop_price=None):
    symbol = ticker.strip().upper().replace(".IS", "")
    price = float(price)
    shares = int(shares)
    if price <= 0 or shares <= 0:
        print("Fiyat ve lot pozitif olmalidir.")
        return

    state = load_state()
    summary = compute_cash_summary(state)
    cost = price * shares

    if cost > summary["free_cash"] + 1e-6:
        print(
            f"Uyari: Islem tutari ({cost:.2f} TL), mevcut serbest nakitten "
            f"({summary['free_cash']:.2f} TL) fazla gorunuyor."
        )

    pos = {
        "ticker": symbol,
        "entry_price": round(price, 4),
        "shares": shares,
        "stop_price": round(float(stop_price), 4) if stop_price is not None else None,
        "entry_date": datetime.now().strftime("%Y-%m-%d"),
    }
    state["open_positions"].append(pos)
    save_state(state)

    new_summary = compute_cash_summary(state)
    print(f"Alis kaydedildi: {symbol} | {shares} lot @ {price:.2f} TL")
    print(f"Serbest Nakit: {new_summary['free_cash']:.2f} TL | Bagli Maliyet: {new_summary['locked_cost']:.2f} TL")


def record_sell(ticker, exit_price, cost_rate=DEFAULT_COST_RATE):
    symbol = ticker.strip().upper().replace(".IS", "")
    exit_price = float(exit_price)
    if exit_price <= 0:
        print("Satis fiyati pozitif olmalidir.")
        return

    state = load_state()
    open_positions = state["open_positions"]
    idx = next((i for i, p in enumerate(open_positions) if p["ticker"] == symbol), None)

    if idx is None:
        print(f"Acik pozisyon bulunamadi: {symbol}")
        return

    pos = open_positions.pop(idx)
    entry_price = float(pos["entry_price"])
    shares = int(pos["shares"])

    gross_pnl = (exit_price - entry_price) * shares
    total_volume = (entry_price + exit_price) * shares
    est_cost = total_volume * (cost_rate / 2.0)
    net_pnl = gross_pnl - est_cost
    ret_pct = ((exit_price - entry_price) / entry_price) * 100.0

    trade_record = {
        "ticker": symbol,
        "shares": shares,
        "entry_price": entry_price,
        "exit_price": round(exit_price, 4),
        "entry_date": pos.get("entry_date"),
        "exit_date": datetime.now().strftime("%Y-%m-%d"),
        "gross_pnl_tl": round(gross_pnl, 2),
        "est_cost_tl": round(est_cost, 2),
        "net_pnl_tl": round(net_pnl, 2),
        "return_pct": round(ret_pct, 2),
    }
    state["closed_trades"].append(trade_record)
    save_state(state)

    new_summary = compute_cash_summary(state)
    print(f"Satis kaydedildi: {symbol} | {shares} lot @ {exit_price:.2f} TL | Net K/Z: {net_pnl:+.2f} TL ({ret_pct:+.2f}%)")
    print(f"Gerceklesen Kasa: {new_summary['total_equity_realized']:.2f} TL | Serbest Nakit: {new_summary['free_cash']:.2f} TL")


def print_status():
    state = load_state()
    summary = compute_cash_summary(state)
    print(f"Baslangic Kasa : {summary['initial_balance']:.2f} TL")
    print(f"Gerceklesen K/Z: {summary['realized_pnl']:+.2f} TL")
    print(f"Bagli Maliyet  : {summary['locked_cost']:.2f} TL")
    print(f"Serbest Nakit  : {summary['free_cash']:.2f} TL")
    print(f"Acik Pozisyon  : {len(state['open_positions'])}")
    for p in state["open_positions"]:
        print(f"  - {p['ticker']}: {p['shares']} lot @ {p['entry_price']:.2f} TL (Stop: {p.get('stop_price')})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanim:")
        print("  python portfolio_cli.py buy HISSE FIYAT LOT [STOP_FIYATI]")
        print("  python portfolio_cli.py sell HISSE SATIS_FIYATI")
        print("  python portfolio_cli.py status")
        sys.exit(1)

    cmd = sys.argv[1].lower()
    if cmd == "buy" and len(sys.argv) >= 5:
        stop_val = sys.argv[5] if len(sys.argv) >= 6 else None
        record_buy(sys.argv[2], sys.argv[3], sys.argv[4], stop_val)
    elif cmd == "sell" and len(sys.argv) >= 4:
        record_sell(sys.argv[2], sys.argv[3])
    elif cmd == "status":
        print_status()
    else:
        print("Gecersiz parametreler.")
