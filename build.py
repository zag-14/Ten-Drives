#!/usr/bin/env python3
"""Ten Drives: opponent-adjusted FBS football ratings.

  python build.py            rebuild the current season (weekly run)
  python build.py --all      rebuild every season from 2021 on
  python build.py --out DIR  where the site's data folder is (default: site/data)

Data: SportsDataverse (CC BY 4.0), from ESPN and CollegeFootballData. No API key needed.
Needs: pip install pandas numpy pyarrow
"""
import argparse, datetime as dt, io, json, math, pathlib, sys, time, urllib.error, urllib.request
import numpy as np, pandas as pd

FIRST = 2021                 # only used to seed 2022; the site shows 2022 on
RAW = "https://raw.githubusercontent.com/sportsdataverse/"
SCHED = RAW + "cfbfastR-data/main/schedules/csv/cfb_schedules_{y}.csv"
TABLE = RAW + "cfbfastR-cfb-data/main/cfb/{t}/parquet/{t}_{y}.parquet"

# ---- model settings, chosen by backtest on 2022-2026 ----
LAM, LAM_FCS = 40.0, 20.0    # how many drives of evidence the preseason rating is worth
CARRY = 0.90                 # share of last season's rating kept as the preseason rating
NEW_FBS, FCS0 = -0.35, -0.75 # points per drive, starting point for teams with no history
HFA = 0.25                   # home edge, points per drive (about 2.7 points a game)
SIGMA = 16.0                 # spread of real margins around the prediction
EXTRA = 1.9                  # points a team scores per game outside its own drives, and in overtime
MU0, POSS0 = 2.2, 10.8       # starting averages: points per drive, drives per game

OFF = {"TD": 7, "FG": 3, "END OF HALF TD": 7}
GIVEN = {"INT TD": 7, "FUMBLE RETURN TD": 7, "FUMBLE TD": 7, "SF": 2, "MISSED FG TD": 7,
         "PUNT TD": 7, "PUNT RETURN TD": 7}
UNFINISHED = {"END OF HALF", "END OF GAME", "END OF QUARTER"}
TURNOVER = {"INT", "INT TD", "FUMBLE", "FUMBLE RETURN TD", "FUMBLE TD"}
phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))


def get(url, optional=False):
    for i in range(4):
        try:
            return urllib.request.urlopen(url, timeout=90).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                if optional: return None
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"could not download {url}")


def table(t, y):
    b = get(TABLE.format(t=t, y=y), optional=True)
    return pd.read_parquet(io.BytesIO(b)) if b else None


def load(y):
    """One row per scheduled game, and one row per team per game with its drive totals."""
    s = pd.read_csv(io.BytesIO(get(SCHED.format(y=y))))
    s = s[(s.home_division == "fbs") | (s.away_division == "fbs")].drop_duplicates("game_id").copy()
    s["et"] = pd.to_datetime(s.start_date, utc=True).dt.tz_convert("America/New_York")
    day = s.et.dt.tz_localize(None).dt.normalize()
    t0 = day.min(); t0 -= pd.Timedelta(days=(t0.dayofweek - 1) % 7)      # weeks run Tuesday to Monday
    s["wk"] = (day - t0).dt.days // 7
    s["done"] = (s.completed == True) & s.home_points.notna() & s.away_points.notna()
    s["neutral"] = s.neutral_site == True
    keep = ["game_id", "wk", "et", "done", "neutral", "conference_game", "season_type", "notes"]
    side = lambda a, b, loc: s[keep + [f"{a}_id", f"{b}_id", f"{a}_points", f"{b}_points", f"{a}_division", f"{b}_division"]] \
        .set_axis(keep + ["t", "o", "pts", "opts", "td", "od"], axis=1).assign(loc=np.where(s.neutral, 0, loc))
    m = pd.concat([side("home", "away", 1), side("away", "home", -1)], ignore_index=True)

    dr = table("drives", y)
    cols = ["n", "val", "all", "start", "sn", "opp", "oppts", "to", "sec", "dpl"]
    if dr is None or dr.empty:
        for c in cols: m[c] = np.nan
    else:
        dr = dr[dr.game_id.isin(s.game_id) & (dr.start_period <= 4) & dr.team_id.notna() & dr.result.notna()].copy()
        dr["t"] = dr.team_id.astype(int)
        home = dr.t == dr.game_id.map(s.set_index("game_id").home_id)
        scored = dr.result.map(OFF).fillna(0.0)
        ytg = np.where(home, 100 - dr.start_yard_line, dr.start_yard_line).astype(float)
        good = (ytg > 0) & (ytg < 100)
        done = ~dr.result.isin(UNFINISHED)
        reach = done & good & ((ytg - dr.yards <= 40) | (scored > 0))
        el = dr.time_elapsed.astype(str).str.extract(r"^(\d+):(\d+)$").astype(float)
        sec = (el[0] * 60 + el[1]).fillna(0)
        q = pd.DataFrame({"game_id": dr.game_id, "t": dr.t, "n": done.astype(float),
            "val": np.where(done, scored - dr.result.map(GIVEN).fillna(0.0), 0), "all": 1.0,
            "start": np.where(good, 100 - ytg, 0), "sn": good.astype(float), "opp": reach.astype(float),
            "oppts": np.where(reach, scored, 0), "to": dr.result.isin(TURNOVER).astype(float),
            "sec": np.where(sec > 0, sec, 0), "dpl": np.where(sec > 0, dr.offensive_plays, 0)})
        m = m.merge(q.groupby(["game_id", "t"], as_index=False).sum(), how="left", on=["game_id", "t"])
    for t, c in (("adv_team", {"scrimmage_plays": "pl", "EPA_explosive": "xpl", "off_yards": "yds", "EPA_overall_off": "epa", "passes": "pas"}),
                 ("adv_situational", {"EPA_success": "suc"})):
        a = table(t, y)
        if a is None or a.empty:
            for v in c.values(): m[v] = np.nan
            continue
        a = a[a.pos_team_id.notna()].assign(t=lambda x: x.pos_team_id.astype(int)).drop_duplicates(["game_id", "t"])
        m = m.merge(a[["game_id", "t", *c]].rename(columns=c), how="left", on=["game_id", "t"])
    b = table("betting", y)
    line = {} if b is None else (-b[b.game_spread_available == True].drop_duplicates("game_id").set_index("game_id").home_team_spread).dropna().to_dict()

    m["y"] = m.val / m.n.where(m.n > 0)
    gap = m.done & m.y.isna()                                            # a few old games have no drives: use the score
    m.loc[gap, "y"] = m.pts[gap] * 0.0855
    m["w"] = m.n.where(m.n > 0).fillna(8.0)
    m.loc[~m.done, "y"] = np.nan
    return s, m, line


def fit(x, ids, prior, fcs):
    """Points per drive = average + offense - defense + home edge, pulled toward each team's prior."""
    ix = {t: i for i, t in enumerate(ids)}; n = len(ids); N = 2 * n + 1
    A = np.zeros((N, N)); b = np.zeros(N)
    if len(x):
        X = np.zeros((len(x), N)); r = np.arange(len(x))
        X[r, x.t.map(ix)] = 1; X[r, n + x.o.map(ix)] = -1; X[:, -1] = 1
        w = x.w.values[:, None]; y = x.y.values - HFA / 2 * x["loc"].values
        A = X.T @ (w * X); b = X.T @ (w[:, 0] * y)
    lam = np.array([LAM_FCS if t in fcs else LAM for t in ids])
    A[range(2 * n), range(2 * n)] += np.r_[lam, lam]
    b[:2 * n] += np.r_[lam * [prior[t][0] for t in ids], lam * [prior[t][1] for t in ids]]
    A[-1, -1] += 30; b[-1] += 30 * MU0
    z = np.linalg.solve(A, b); O, D, mu = z[:n], z[n:2 * n], z[-1]
    f = np.array([t not in fcs for t in ids]); mo, md = O[f].mean(), D[f].mean()
    return {t: (O[i] - mo, D[i] - md) for t, i in ix.items()}, mu + mo - md


def pace(g, ids):
    """Drives per team per game = average + one team + the other."""
    ix = {t: i for i, t in enumerate(ids)}; n = len(ids); N = n + 1
    A = np.zeros((N, N)); b = np.zeros(N)
    if len(g):
        X = np.zeros((len(g), N)); r = np.arange(len(g)); X[r, g.t.map(ix)] = 1; X[r, g.o.map(ix)] = 1; X[:, -1] = 1
        A = X.T @ X; b = X.T @ g.poss.values
    A[range(n), range(n)] += 6; A[-1, -1] += 5; b[-1] += 5 * POSS0
    z = np.linalg.solve(A, b); return {t: z[i] for t, i in ix.items()}, z[-1]


def predict(R, mu, P, p0, h, a, loc):
    nd = p0 + P[h] + P[a]
    ph = nd * (mu + R[h][0] - R[a][1] + HFA / 2 * loc) + EXTRA
    pa = nd * (mu + R[a][0] - R[h][1] - HFA / 2 * loc) + EXTRA
    return max(ph, 0), max(pa, 0), phi((ph - pa) / SIGMA)


def r1(v, k=1): return None if v is None or not np.isfinite(v) else round(float(v), k)


def season(y, carry):
    s, m, line = load(y)
    fcs = set(m[m.td != "fbs"].t); ids = sorted(set(m.t)); fbs = [t for t in ids if t not in fcs]
    if len(fbs) < 125: raise RuntimeError(f"{y}: only {len(fbs)} FBS teams in the schedule")
    c = {int(k): v for k, v in (carry or {}).items() if k != "fcs"}; cf = (carry or {}).get("fcs", [FCS0, FCS0])
    prior = {t: cf if t in fcs else ([CARRY * v for v in c[t]] if t in c else ([NEW_FBS] * 2 if c else [0.0, 0.0])) for t in ids}
    done = m[m.done & m.y.notna()]
    both = done[done.n.notna()].groupby("game_id").filter(lambda q: len(q) == 2)
    poss = both.groupby("game_id").n.mean(); pg = done[(done.game_id.isin(poss.index))].drop_duplicates("game_id").assign(poss=lambda q: q.game_id.map(poss))
    last = int(done.wk.max()) if len(done) else -1
    snap = [(*fit(done[done.wk < k], ids, prior, fcs), *pace(pg[pg.wk < k], ids)) for k in range(last + 2)]
    R, mu, P, p0 = snap[-1]
    net = {t: sum(R[t]) for t in ids}
    bar = sorted((net[t] for t in fbs), reverse=True)[11]                # the 12th-best team

    names = {}
    for a in ("home", "away"):
        for i, n, cf_ in zip(s[f"{a}_id"], s[f"{a}_team"], s[f"{a}_conference"]): names[int(i)] = (n, cf_ if isinstance(cf_, str) else "FCS")
    title = m.notes.fillna("").str.contains("Championship") & (m.season_type == "regular")
    m["cg"] = (m.conference_game == True) & ~title
    done = m[m.done]
    teams = []
    for t in fbs:
        g = done[done.t == t]; W = g.pts > g.opts; mar = (g.pts - g.opts).values
        exp = phi(mar.mean() / mar.std(ddof=1)) if len(g) > 2 and mar.std(ddof=1) > 0 else None
        opp = list(g.o); nc = list(g[~g.cg & ~title.loc[g.index] & (g.season_type == "regular")].o)
        avg = lambda L, f: np.mean([f(j) for j in L]) if L else np.nan
        wab = sum(float(w) - phi((p0 + P[t] + P[j]) * (bar - net[j] + HFA * l) / SIGMA) for w, j, l in zip(W, opp, g["loc"]))
        f = g[g.od == "fbs"]; e = done[(done.o == t) & (done.td == "fbs") & done.game_id.isin(f.game_id)]
        def factors(q):
            q = q[q.pl.notna() & q["all"].notna()]; S = q.sum(numeric_only=True); d = lambda a, b, k=1.0: k * S[a] / S[b] if len(q) and S[b] else np.nan
            return [r1(d("suc", "pl", 100)), r1(d("xpl", "pl", 100)), r1(d("oppts", "opp"), 2), r1(d("start", "sn")), r1(d("to", "all", 100)),
                    r1(d("yds", "pl"), 2), r1(d("epa", "pl"), 3), r1(d("pas", "pl", 100)), r1(d("sec", "dpl"))]
        cgm = g[g.cg]
        teams.append({"id": int(t), "n": names[t][0], "c": names[t][1], "w": int(W.sum()), "l": int((~W).sum()),
            "cw": int((cgm.pts > cgm.opts).sum()), "cl": int((cgm.pts < cgm.opts).sum()),
            "o": r1(10 * (mu + R[t][0]), 2), "d": r1(10 * (mu - R[t][1]), 2), "net": r1(10 * net[t], 2), "t": r1(p0 + 2 * P[t], 2),
            "luck": r1(W.mean() - exp, 3) if exp is not None else None,
            "sos": r1(10 * avg(opp, lambda j: net[j]), 2), "so": r1(10 * avg(opp, lambda j: mu + R[j][0]), 2), "sd": r1(10 * avg(opp, lambda j: mu - R[j][1]), 2),
            "nc": r1(10 * avg(nc, lambda j: net[j]), 2), "wab": r1(wab, 2) if len(g) else None,
            "hist": [r1(10 * sum(z[0][t]), 2) for z in snap], "fo": factors(f), "fd": factors(e)})

    games, log = [], []
    for q in s.sort_values(["et", "game_id"]).itertuples():
        h, a, k = int(q.home_id), int(q.away_id), int(q.wk); loc = 0 if q.neutral else 1
        Z = snap[min(k, len(snap) - 1)] if q.done else snap[-1]
        ph, pa, wp = predict(*Z, h, a, loc)
        ln = line.get(q.game_id)
        rec = {"id": int(q.game_id), "k": k, "d": q.et.strftime("%Y-%m-%d"), "tm": None if q.start_time_tbd == True else q.et.strftime("%H:%M"),
               "h": h, "a": a, "x": int(q.neutral), "ph": r1(ph), "pa": r1(pa), "wp": r1(wp, 3), "ln": r1(ln) if ln is not None else None,
               "nt": q.notes if isinstance(q.notes, str) else None}
        if q.done:
            nx = snap[min(k + 1, len(snap) - 1)][0]; ch = lambda t: r1(10 * (sum(nx[t]) - sum(Z[0][t])), 1)
            rec |= {"hs": int(q.home_points), "as": int(q.away_points), "ch": ch(h), "ca": ch(a)}
            if h not in fcs and a not in fcs: log.append((ph - pa, q.home_points - q.away_points, ln, wp))
        games.append(rec)
    L = pd.DataFrame(log, columns=["p", "m", "ln", "wp"]).astype(float); V = L[L.ln.notna()]; pk = V[V.ln != 0]
    acc = None if L.empty else {"n": len(L), "miss": r1((L.p - L.m).abs().mean(), 2), "win": r1(100 * (np.sign(L.p) == np.sign(L.m)).mean()),
        "vmiss": r1((V.ln - V.m).abs().mean(), 2), "vwin": r1(100 * (np.sign(pk.ln) == np.sign(pk.m)).mean())}
    lab = []
    for k in range(int(s.wk.max()) + 1):
        g = s[s.wk == k]
        if g.empty: lab.append(None); continue
        span = lambda d: f"{d:%b} {d.day}"; a, b = g.et.min(), g.et.max()
        rng = span(a) if a.date() == b.date() else f"{span(a)}–{span(b) if a.month != b.month else b.day}"
        lab.append(f"{'Week ' + str(k) if (g.season_type == 'regular').any() else 'Bowls'}, {rng}")
    others = {int(t): names[t][0] for t in fcs}
    out = {"season": y, "through": done.et.max().strftime("%Y-%m-%d") if len(done) else None, "played": int(s.done.sum()), "scheduled": len(s),
           "mu": r1(10 * mu, 2), "poss": r1(p0, 2), "pace0": r1(p0, 3), "hfa": HFA, "sigma": SIGMA, "extra": EXTRA, "bar": r1(10 * bar, 2),
           "acc": acc, "weeks": lab, "fcs": others, "teams": sorted(teams, key=lambda q: -q["net"]), "games": games}
    nxt = {str(t): [round(v, 4) for v in R[t]] for t in fbs}
    fp = [R[t] for t in set(done.t) & fcs]
    nxt["fcs"] = [round(float(v), 4) for v in np.mean(fp, axis=0)] if fp else list(cf)
    return out, nxt, L


def dump(p, o):
    """JSON with one record per line, so weekly changes are easy to review."""
    j = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    p.write_text("{\n" + ",\n".join(f"{j(k)}:" + ("[\n" + ",\n".join(map(j, v)) + "\n]" if isinstance(v, list) and v and isinstance(v[0], dict) else j(v)) for k, v in o.items()) + "\n}\n", encoding="utf-8")


def main():
    a = argparse.ArgumentParser(); a.add_argument("--all", action="store_true"); a.add_argument("--out", default="site/data"); a = a.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    today = dt.datetime.now(dt.timezone.utc); cur = today.year if today.month >= 8 else today.year - 1
    rd = lambda n, d: json.loads((out / n).read_text(encoding="utf-8")) if (out / n).exists() else d
    pri, idx = rd("priors.json", {}), rd("seasons.json", {"seasons": {}})
    full = a.all or str(cur) not in pri
    if get(SCHED.format(y=cur), optional=True) is None:
        print(f"{cur}: schedule not published yet; nothing to update"); return
    for y in range(FIRST if full else cur, cur + 1):
        o, nxt, _ = season(y, pri.get(str(y)))
        old = rd(f"{y}.json", None)
        if old and not a.all and o["played"] < old["played"]: sys.exit(f"{y}: source now has fewer games ({o['played']}) than last time ({old['played']}); kept the old data")
        pri[str(y + 1)] = nxt
        if y > FIRST:
            dump(out / f"{y}.json", o); idx["seasons"][str(y)] = {"through": o["through"], "played": o["played"], "acc": o["acc"]}
        print(f"{y}: {o['played']} of {o['scheduled']} games, through {o['through']}. Top five: " + ", ".join(f"{t['n']} {t['net']:+.1f}" for t in o["teams"][:5]), o["acc"])
    idx["current"] = str(cur); idx["built"] = today.strftime("%Y-%m-%dT%H:%MZ")
    dump(out / "priors.json", pri); dump(out / "seasons.json", idx)


if __name__ == "__main__": main()
