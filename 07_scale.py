"""第七步：隐式需求规模的敏感性分析
scale 同时缩放缺车型与冲击型隐式需求，考察：
  隐式需求占比 -> 反馈带来的识别率提升
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from exp_common import load_panel, build, BASE_FEATS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

full = load_panel()
SCALES = [0.25, 0.5, 1.0, 2.0, 4.0]
P_LIST, SEEDS = [0.0, 0.4, 1.0], [0, 1, 2]
rows = []

for scale in SCALES:
    for p in P_LIST:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            data = build(full, rng, p, scale=scale)
            cut = data.t.quantile(0.8)
            tr, te = data[data.t <= cut], data[data.t > cut]
            feats = BASE_FEATS if p == 0 else BASE_FEATS + ["F_now"]

            model = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.06,
                                 subsample=0.8, colsample_bytree=0.8,
                                 objective="count:poisson", random_state=seed, n_jobs=4)
            model.fit(tr[feats], tr.y)
            pred = np.maximum(model.predict(te[feats]), 0)
            y = te.y.to_numpy()
            sm = te.shock_next == 1
            pred_adj = np.maximum(pred, (te.D + te.F).to_numpy())

            rows.append(dict(
                scale=scale, p=p, seed=seed,
                隐式占比=1 - te.D.sum() / te.D_true.sum(),
                仅特征=np.minimum(pred, y).sum() / y.sum(),
                校正后=np.minimum(pred_adj, y).sum() / y.sum(),
                冲击校正后=np.minimum(pred_adj[sm], y[sm]).sum() / y[sm].sum()))
        r = pd.DataFrame(rows).query("scale==@scale and p==@p")
        print(f"scale={scale:<5} p={p:<4} 隐式占比={r.隐式占比.mean():.3f}  "
              f"仅特征={r.仅特征.mean():.4f}  校正后={r.校正后.mean():.4f}  "
              f"冲击校正后={r.冲击校正后.mean():.4f}")

res = pd.DataFrame(rows)
res.to_csv("data/scale_sensitivity.csv", index=False)
summ = res.groupby(["scale", "p"])[["隐式占比", "仅特征", "校正后", "冲击校正后"]].mean()
print("\n=== 汇总 ===")
print(summ.round(4).to_string())

print("\n=== 反馈带来的识别率提升（相对同 scale 的无反馈基线，单位：百分点）===")
for scale in SCALES:
    sub = summ.loc[scale]
    hidden = sub.隐式占比.iloc[0]
    print(f"隐式占比 {hidden:.1%}: ", end="")
    for p in [0.4, 1.0]:
        gain_feat = 100 * (sub.loc[p, "仅特征"] - sub.loc[0.0, "仅特征"])
        gain_adj = 100 * (sub.loc[p, "校正后"] - sub.loc[0.0, "校正后"])
        gain_shock = 100 * (sub.loc[p, "冲击校正后"] - sub.loc[0.0, "冲击校正后"])
        print(f"  [p={p}] 仅特征{gain_feat:+.1f} 校正{gain_adj:+.1f} 冲击{gain_shock:+.1f}", end="")
    print()

# 图：横轴为隐式需求占比
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
colors = {0.0: "#9AA5B1", 0.4: "#5B7FA6", 1.0: "#C9866B"}
for ax, metric, title in zip(axes, ["校正后", "冲击校正后"],
                             ["整体需求识别率", "需求冲击时段识别率"]):
    for p in P_LIST:
        xs, ys = [], []
        for scale in SCALES:
            s = summ.loc[scale]
            xs.append(100 * s.隐式占比.iloc[0])
            ys.append(100 * s.loc[p, metric])
        ax.plot(xs, ys, marker="o", color=colors[p], label=f"p={p}")
    ax.set_xlabel("隐式需求占真实需求的比例（%）")
    ax.set_ylabel("识别率（%）")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig-scale-sensitivity.png", dpi=180, facecolor="white")
print("\n已输出: data/scale_sensitivity.csv, fig-scale-sensitivity.png")
