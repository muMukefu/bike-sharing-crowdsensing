"""第一步：数据清洗 + 网格化聚合
输出：
  data/grid_panel.csv   每个 (网格, 小时) 的借车数 D、还车数 R
  fig-demand-temporal.png  时间维度上的需求形态
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 1. 读取与清洗 ----------
df = pd.read_csv("data/mobike_shanghai_sample_clean.csv")
df["start_time"] = pd.to_datetime(df["start_time"])
df["end_time"] = pd.to_datetime(df["end_time"])

n0 = len(df)
df = df[(df.duration > 0) & (df.duration <= 180)]          # 过滤异常时长
df = df[(df.end_time - df.start_time).dt.total_seconds() > 0]  # 终点时间必须晚于起点
print(f"清洗: {n0} -> {len(df)} 条 (剔除 {n0 - len(df)} 条)")

# ---------- 2. 网格化（约 500m x 500m） ----------
LNG_STEP = 0.005    # 上海纬度下 1°经度 ≈ 95.5km，0.005° ≈ 477m
LAT_STEP = 0.0045   # 1°纬度 ≈ 111km，0.0045° ≈ 500m
X0, Y0 = 121.17, 30.84

def grid_of(x, y):
    gx = np.floor((x - X0) / LNG_STEP).astype(int)
    gy = np.floor((y - Y0) / LAT_STEP).astype(int)
    return gx, gy

df["gx"], df["gy"] = grid_of(df.start_location_x, df.start_location_y)
df["ex"], df["ey"] = grid_of(df.end_location_x, df.end_location_y)
df["tbin"] = df.start_time.dt.floor("h")
df["ebin"] = df.end_time.dt.floor("h")

# ---------- 3. 聚合借车量 D 与还车量 R ----------
D = (df.groupby(["gx", "gy", "tbin"]).size()
       .rename("D").reset_index().rename(columns={"tbin": "t"}))
R = (df.groupby(["ex", "ey", "ebin"]).size()
       .rename("R").reset_index()
       .rename(columns={"ex": "gx", "ey": "gy", "ebin": "t"}))

panel = pd.merge(D, R, on=["gx", "gy", "t"], how="outer").fillna(0)
panel[["D", "R"]] = panel[["D", "R"]].astype(int)
panel = panel.sort_values(["gx", "gy", "t"]).reset_index(drop=True)
panel.to_csv("data/grid_panel.csv", index=False)

print(f"网格数: {panel.groupby(['gx','gy']).ngroups}")
print(f"时段数: {panel.t.nunique()}  面板行数: {len(panel)}")
print(f"借车总量 D={panel.D.sum()}  还车总量 R={panel.R.sum()}")
print("\n每个网格-时段的借车量分布:")
print(panel.D.describe())

# ---------- 4. 时间形态可视化 ----------
hourly = df.set_index("start_time").resample("h").size()
fig, axes = plt.subplots(2, 1, figsize=(11, 7))

axes[0].plot(hourly.index, hourly.values, lw=0.9, color="#5B7FA6")
axes[0].set_title("全区域逐小时借车量（2016 年 8 月）")
axes[0].set_ylabel("订单数")
axes[0].grid(alpha=0.3)

tmp = df.copy()
tmp["hour"] = tmp.start_time.dt.hour
tmp["is_weekend"] = tmp.start_time.dt.dayofweek >= 5
prof = tmp.groupby(["is_weekend", "hour"]).size().unstack(0)
prof.columns = ["工作日", "周末"]
prof.plot(ax=axes[1], color=["#5B7FA6", "#C9866B"], marker="o", ms=4)
axes[1].set_title("平均日内形态：早晚高峰与周末差异")
axes[1].set_xlabel("小时")
axes[1].set_ylabel("平均订单数")
axes[1].set_xticks(range(0, 24, 2))
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig-demand-temporal.png", dpi=180, facecolor="white")
print("\n已输出: data/grid_panel.csv, fig-demand-temporal.png")
