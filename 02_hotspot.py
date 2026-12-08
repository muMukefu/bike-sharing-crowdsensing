"""第二步：筛选热点网格，并补齐完整时间序列
输出 data/hot_panel.csv  (网格 x 全部小时, 缺测补 0)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

THRESH = 100          # 月借车量阈值
LNG_STEP, LAT_STEP = 0.005, 0.0045
X0, Y0 = 121.17, 30.84

panel = pd.read_csv("data/grid_panel.csv", parse_dates=["t"])

# ---------- 1. 按月度总借车量筛选热点网格 ----------
total = panel.groupby(["gx", "gy"]).D.sum().rename("total_D")
hot = total[total >= THRESH].index
print(f"月借车量>={THRESH} 的热点网格: {len(hot)} / {total.size}")
print(f"热点网格承接了 {total.loc[hot].sum() / total.sum():.1%} 的订单")

hp = panel.set_index(["gx", "gy"]).loc[hot].reset_index()

# ---------- 2. 补齐完整时间轴 ----------
all_t = pd.date_range(panel.t.min().floor("D"), panel.t.max().ceil("h"), freq="h")
grids = hp[["gx", "gy"]].drop_duplicates()
full = grids.merge(pd.DataFrame({"t": all_t}), how="cross")
full = full.merge(hp, on=["gx", "gy", "t"], how="left").fillna(0)
full[["D", "R"]] = full[["D", "R"]].astype(int)
full = full.sort_values(["gx", "gy", "t"]).reset_index(drop=True)
full.to_csv("data/hot_panel.csv", index=False)

print(f"完整面板: {len(full)} 行 = {len(grids)} 网格 x {len(all_t)} 小时")
print(f"热点网格每小时的借车量: 均值 {full.D.mean():.2f}, 中位数 {full.D.median():.0f}, 最大 {full.D.max()}")
print(f"D==0 的比例: {(full.D == 0).mean():.1%}")

# ---------- 3. 热点网格空间分布 ----------
cen = grids.copy()
cen["lng"] = X0 + (cen.gx + 0.5) * LNG_STEP
cen["lat"] = Y0 + (cen.gy + 0.5) * LAT_STEP
cen["total_D"] = total.loc[hot].values

fig, ax = plt.subplots(figsize=(7.5, 7))
sc = ax.scatter(cen.lng, cen.lat, s=np.sqrt(cen.total_D) * 1.6,
                c=cen.total_D, cmap="YlOrRd", alpha=0.75, edgecolors="none")
ax.set_title(f"热点网格空间分布（月借车量 ≥ {THRESH}）")
ax.set_xlabel("经度")
ax.set_ylabel("纬度")
plt.colorbar(sc, label="月借车量")
plt.tight_layout()
plt.savefig("fig-hotspot-grids.png", dpi=180, facecolor="white")
print("已输出: data/hot_panel.csv, fig-hotspot-grids.png")
