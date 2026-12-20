"""League-independent market and checkpoint calculations. Probabilities in percent."""
import math
import pandas as pd


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (ValueError, TypeError):
        return None


def snapshot_age(state, now):
    ts = number(state.get("scan_started", state.get("timestamp")))
    return now - ts if ts and 0 < ts <= now else None


def market(names, odds, probs):
    prices = {k: number(odds.get(k)) for k in names}
    prices = {k: v for k, v in prices.items() if v and 1 < v < 90}
    weights = {k: number(probs.get(k)) for k in names}
    valid = all(v is not None and 0 <= v <= 100 for v in weights.values())
    valid = valid and abs(sum(weights.values()) - 100) <= 0.6
    book = sum(1 / v for v in prices.values()) if len(prices) == len(names) else None
    rows = []
    for k, price in prices.items():
        p = weights[k] / sum(weights.values()) if valid else None
        implied = 100 / price
        rows.append({"Barem": k, "Oran": price, "Başabaş %": implied,
                     "Marjsız %": implied / book if book else None,
                     "Model %": p * 100 if valid else None,
                     "Adil oran": 1 / p if p else None,
                     "EV %": (p * price - 1) * 100 if valid else None})
    return pd.DataFrame(rows), (book - 1) * 100 if book else None


def replay(log, cfg, minute, threshold):
    """One pre-specified minute per game, no search across later prices."""
    rows = []
    if log.empty:
        return pd.DataFrame()
    mins = log.check_time.str.extract(r'Minute\s+(\d+)', expand=False)
    sample = log[mins == str(minute)].drop_duplicates("game_id", keep="first")
    names = list(cfg["barem_odd_cols"])
    for record in sample.to_dict("records"):
        if record["status"] != "COMPLETED" or record["actual_range"] not in names:
            continue
        odds = {k: record.get(v) for k, v in cfg["barem_odd_cols"].items()}
        probs = {k: record.get(v) for k, v in cfg["barem_prob_cols"].items()}
        table, _ = market(names, odds, probs)
        if table.empty or table["EV %"].isna().all():
            continue
        pick = table.loc[table["EV %"].idxmax()]
        if pick["EV %"] < threshold:
            continue
        hit = pick["Barem"] == record["actual_range"]
        rows.append({"Tarih": record["date"], "Maç": record["game_name"],
                     **pick.to_dict(), "Sonuç": record["actual_range"],
                     "İsabet": hit, "Net": pick["Oran"] - 1 if hit else -1})
    return pd.DataFrame(rows)


def team_form(df):
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame({"Takım": df[side+"_team"], "Attığı": df[side+"_total"],
                     "Yediği": df[other+"_total"], "Galibiyet %": 100.0 *
                     (df[side+"_total"] > df[other+"_total"]),
                     "Toplam": df.total_score}))
    return pd.concat(sides).groupby("Takım").agg(
        Maç=("Toplam", "size"), **{k: (k, "mean") for k in
        ("Attığı", "Yediği", "Galibiyet %", "Toplam")}).sort_values("Maç", ascending=False)
