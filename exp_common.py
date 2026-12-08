"""公共模块：数据聚合、需求冲击与众包反馈合成、特征构建"""
import numpy as np
import pandas as pd

STEP, LAT_STEP = 0.01, 0.009
FREQ, SLOTS_PER_DAY = "2h", 12
TOP_N, ALPHA = 200, 0.5
SHOCK_RATE, SHOCK_LEN, SHOCK_LAM = 0.03, 2, 4.0
PEAK_HOURS = {6, 8, 16, 18}
X0, Y0 = 121.17, 30.84
KEYS = ["gx", "gy"]

BASE_FEATS = ["D_lag1", "D_lag2", "D_lag3", "R_lag1", "D_yday", "D_lweek",
              "net_cum", "hour", "dow", "is_weekend"]


def load_panel(path="data/mobike_shanghai_sample_clean.csv"):
    df = pd.read_csv(path)
    df["start_time"] = pd.to_datetime(df["start_time"])
    df["end_time"] = pd.to_datetime(df["end_time"])
    df = df[(df.duration > 0) & (df.duration <= 180)]
    df = df[(df.end_time - df.start_time).dt.total_seconds() > 0]
    df["gx"] = np.floor((df.start_location_x - X0) / STEP).astype(int)
    df["gy"] = np.floor((df.start_location_y - Y0) / LAT_STEP).astype(int)
    df["ex"] = np.floor((df.end_location_x - X0) / STEP).astype(int)
    df["ey"] = np.floor((df.end_location_y - Y0) / LAT_STEP).astype(int)
    df["t"], df["te"] = df.start_time.dt.floor(FREQ), df.end_time.dt.floor(FREQ)

    D = df.groupby(KEYS + ["t"]).size().rename("D").reset_index()
    R = (df.groupby(["ex", "ey", "te"]).size().rename("R").reset_index()
           .rename(columns={"ex": "gx", "ey": "gy", "te": "t"}))
    tot = D.groupby(KEYS).D.sum().sort_values(ascending=False)
    hot = tot.head(TOP_N).index
    all_t = pd.date_range(df.t.min(), df.t.max(), freq=FREQ)
    full = (pd.DataFrame(list(hot), columns=KEYS)
            .merge(pd.DataFrame({"t": all_t}), how="cross"))
    full = full.merge(D, on=KEYS + ["t"], how="left").merge(R, on=KEYS + ["t"], how="left").fillna(0)
    full[["D", "R"]] = full[["D", "R"]].astype(int)
    return full.sort_values(KEYS + ["t"]).reset_index(drop=True)


def make_shocks(data, rng):
    shock = np.zeros(len(data))
    n_slots = data.groupby(KEYS).size().iloc[0]
    for _, idx in data.groupby(KEYS).indices.items():
        idx = np.asarray(idx)
        n_start = max(1, int(SHOCK_RATE * n_slots / SHOCK_LEN))
        starts = rng.choice(n_slots - SHOCK_LEN, size=n_start, replace=False)
        for s in starts:
            shock[idx[s:s + SHOCK_LEN]] = 1
    return shock


def build(data, rng, p, scale=1.0):
    data = data.copy()
    net = (data.R - data.D).groupby([data.gx, data.gy]).cumsum()
    stock = net - net.groupby([data.gx, data.gy]).transform("min")
    thr = stock.groupby([data.gx, data.gy]).transform(lambda s: s.quantile(0.25))
    shortage = (stock <= thr) & (data.D > 0)

    data["shock"] = make_shocks(data, rng)
    data["U"] = (rng.poisson(ALPHA * scale * data.D * shortage)
                 + rng.poisson(SHOCK_LAM * scale * data.shock))
    data["D_true"] = data.D + data.U
    data["F"] = rng.binomial(data.U, p) if p > 0 else 0

    g = data.groupby(KEYS)
    for k in (1, 2, 3):
        data[f"D_lag{k}"] = g.D.shift(k)
    data["R_lag1"] = g.R.shift(1)
    data["D_yday"] = g.D.shift(SLOTS_PER_DAY)
    data["D_lweek"] = g.D.shift(7 * SLOTS_PER_DAY)
    data["net_cum"] = net.groupby([data.gx, data.gy]).shift(1)
    data["F_now"] = data.F
    data["hour"] = data.t.dt.hour
    data["dow"] = data.t.dt.day_of_week
    data["is_weekend"] = (data.dow >= 5).astype(int)
    data["peak"] = data.hour.isin(PEAK_HOURS).astype(int)
    data["y"] = data.groupby(KEYS).D_true.shift(-1)
    data["shock_next"] = data.groupby(KEYS).shock.shift(-1)
    return data.dropna(subset=["y"] + BASE_FEATS)
