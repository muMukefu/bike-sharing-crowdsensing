"""第四步（修正版）：未满足需求 = 缺车驱动 + 独立需求冲击
冲击在订单数据中不可见，仅能通过众包反馈被感知，
用于检验反馈是否带来订单特征之外的增量信息。
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

STEP, LAT_STEP = 0.01, 0.009
FREQ, SLOTS_PER_DAY = "2h", 12
TOP_N, ALPHA = 200, 0.5
SHOCK_RATE, SHOCK_LEN, SHOCK_LAM = 0.03, 2, 4.0   # 冲击覆盖率/持续时段/强度
X0, Y0 = 121.17, 30.84
KEYS = ["gx", "gy"]

# ---------- 1. 聚合（与 03 相同） ----------
df = pd.read_csv("data/mobike_shanghai_sample_clean.csv")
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
full = full.sort_values(KEYS + ["t"]).reset_index(drop=True)

BASE_FEATS = ["D_lag1", "D_lag2", "D_lag3", "R_lag1", "D_yday", "D_lweek",
              "net_cum", "hour", "dow", "is_weekend"]


def make_shocks(data, rng):
    """每个网格随机生成持续 SHOCK_LEN 个时段的需求冲击"""
    shock = np.zeros(len(data))
    n_slots = data.groupby(KEYS).size().iloc[0]
    for _, idx in data.groupby(KEYS).indices.items():
        idx = np.asarray(idx)
        n_start = max(1, int(SHOCK_RATE * n_slots / SHOCK_LEN))
        starts = rng.choice(n_slots - SHOCK_LEN, size=n_start, replace=False)
        for s in starts:
            shock[idx[s:s + SHOCK_LEN]] = 1
    return shock


def build(data, rng, p):
    data = data.copy()
    net = (data.R - data.D).groupby([data.gx, data.gy]).cumsum()
    stock = net - net.groupby([data.gx, data.gy]).transform("min")
    thr = stock.groupby([data.gx, data.gy]).transform(lambda s: s.quantile(0.25))
    shortage = (stock <= thr) & (data.D > 0)

    data["shock"] = make_shocks(data, rng)
    u_base = rng.poisson(ALPHA * data.D * shortage)          # 可由订单解释的部分
    u_shock = rng.poisson(SHOCK_LAM * data.shock)            # 订单中不可见的部分
    data["U"] = u_base + u_shock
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
    data["y"] = data.groupby(KEYS).D_true.shift(-1)
    data["shock_next"] = data.groupby(KEYS).shock.shift(-1)   # 下一时段是否处于冲击中
    return data.dropna(subset=["y"] + BASE_FEATS)


P_LIST = [0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
SEEDS = [0, 1, 2]
results = []
for p in P_LIST:
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        data = build(full, rng, p)
        cut = data.t.quantile(0.8)
        tr, te = data[data.t <= cut], data[data.t > cut]
        feats = BASE_FEATS if p == 0 else BASE_FEATS + ["F_now"]

        model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.06,
                             subsample=0.8, colsample_bytree=0.8,
                             objective="count:poisson", random_state=seed, n_jobs=4)
        model.fit(tr[feats], tr.y)
        pred = np.maximum(model.predict(te[feats]), 0)

        shock_mask = te.shock_next == 1
        results.append(dict(
            p=p, seed=seed,
            MAE=mean_absolute_error(te.y, pred),
            RMSE=mean_squared_error(te.y, pred) ** 0.5,
            F1=f1_score((te.y >= 2).astype(int), (pred >= 2).astype(int), zero_division=0),
            MAE_shock=mean_absolute_error(te.y[shock_mask], pred[shock_mask]),
            n_shock=int(shock_mask.sum())))
        r = results[-1]
        print(f"p={p:<5} seed={seed}  MAE={r['MAE']:.4f}  RMSE={r['RMSE']:.4f}  "
              f"F1={r['F1']:.4f}  冲击时段MAE={r['MAE_shock']:.4f} (n={r['n_shock']})")
        if p == 0.4 and seed == 0:
            imp = pd.Series(model.feature_importances_, index=feats).sort_values(ascending=False)
            print("\n特征重要性排序（p=0.4）:")
            print(imp.round(4).to_string())

res = pd.DataFrame(results)
res.to_csv("data/ab_results_shock.csv", index=False)
print("\n=== 按反馈覆盖率 p 汇总 ===")
print(res.groupby("p")[["MAE", "RMSE", "F1", "MAE_shock"]].mean().round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, metric, title in zip(axes, ["MAE", "F1", "MAE_shock"],
                             ["整体 MAE（越低越好）", "高需求时段 F1（越高越好）",
                              "需求冲击时段 MAE（越低越好）"]):
    m, s = res.groupby("p")[metric].mean(), res.groupby("p")[metric].std()
    ax.errorbar(m.index, m.values, yerr=s.values, marker="o", capsize=4, color="#5B7FA6")
    ax.set_xlabel("众包反馈覆盖率 p")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.set_xticks(P_LIST)
plt.tight_layout()
plt.savefig("fig-ab-feedback.png", dpi=180, facecolor="white")
print("\n已输出: data/ab_results_shock.csv, fig-ab-feedback.png")
