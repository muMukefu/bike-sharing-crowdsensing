"""第六步：需求识别率（按真实需求加权的覆盖率）
数据可见率 = Σ(D+F) / Σ(D+U)      —— 不训练模型，数据本身能看见多少
预测识别率 = Σ min(ŷ, y) / Σ y     —— 模型调整后能看见多少
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from exp_common import load_panel, build, BASE_FEATS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

full = load_panel()
P_LIST, SEEDS = [0.0, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00], [0, 1, 2]
rows = []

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
        y = te.y.to_numpy()

        cov_pred = np.minimum(pred, y).sum() / y.sum()
        cov_data = (te.D + te.F).sum() / te.D_true.sum()
        sm = te.shock_next == 1
        cov_shock = np.minimum(pred[sm], y[sm]).sum() / y[sm].sum()

        # 反馈直接校正：订单+反馈作为真实需求的下限
        pred_adj = np.maximum(pred, (te.D + te.F).to_numpy())
        cov_adj = np.minimum(pred_adj, y).sum() / y.sum()
        cov_adj_shock = np.minimum(pred_adj[sm], y[sm]).sum() / y[sm].sum()

        rows.append(dict(p=p, seed=seed, 数据可见率=cov_data, 预测识别率=cov_pred,
                         校正后识别率=cov_adj, 冲击时段识别率=cov_shock,
                         冲击时段校正后=cov_adj_shock, MAE=mean_absolute_error(y, pred)))
        print(f"p={p:<5} seed={seed}  数据可见率={cov_data:.4f}  "
              f"预测识别率={cov_pred:.4f}  校正后={cov_adj:.4f}  "
              f"冲击时段={cov_shock:.4f}->{cov_adj_shock:.4f}")

res = pd.DataFrame(rows)
res.to_csv("data/coverage_results.csv", index=False)
print("\n=== 按 p 汇总（3 种子均值）===")
print(res.groupby("p")[["数据可见率", "预测识别率", "校正后识别率",
                        "冲击时段识别率", "冲击时段校正后", "MAE"]].mean().round(4).to_string())

fig, ax = plt.subplots(figsize=(8.5, 4.8))
for col, color, marker in [("数据可见率", "#9AA5B1", "s"),
                           ("预测识别率", "#5B7FA6", "o"),
                           ("校正后识别率", "#4C9A6C", "D"),
                           ("冲击时段校正后", "#C9866B", "^")]:
    m = res.groupby("p")[col].mean()
    s = res.groupby("p")[col].std()
    ax.errorbar(m.index, m.values * 100, yerr=s.values * 100,
                marker=marker, capsize=4, label=col, color=color)
ax.set_xlabel("众包反馈覆盖率 p")
ax.set_ylabel("识别率（%）")
ax.set_title("需求识别率随反馈覆盖率的变化")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig-coverage.png", dpi=180, facecolor="white")
print("\n已输出: data/coverage_results.csv, fig-coverage.png")
