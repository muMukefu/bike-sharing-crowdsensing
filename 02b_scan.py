"""参数扫描：选择合适的网格尺寸与时间粒度
评价指标：热点网格上的平均需求、零值比例
"""
import numpy as np
import pandas as pd

df = pd.read_csv("data/mobike_shanghai_sample_clean.csv")
df["start_time"] = pd.to_datetime(df["start_time"])
df["end_time"] = pd.to_datetime(df["end_time"])
df = df[(df.duration > 0) & (df.duration <= 180)]
df = df[(df.end_time - df.start_time).dt.total_seconds() > 0]

X0, Y0 = 121.17, 30.84
rows = []
for step, name in [(0.005, "500m"), (0.01, "1km"), (0.02, "2km")]:
    lat_step = step * 0.9
    df["gx"] = np.floor((df.start_location_x - X0) / step).astype(int)
    df["gy"] = np.floor((df.start_location_y - Y0) / lat_step).astype(int)
    for freq in ["1h", "2h", "3h"]:
        df["t"] = df.start_time.dt.floor(freq)
        g = df.groupby(["gx", "gy", "t"]).size().rename("D").reset_index()
        tot = g.groupby(["gx", "gy"]).D.sum().sort_values(ascending=False)
        hot = tot.head(200).index                      # 取需求最高的 200 个网格
        hh = g.set_index(["gx", "gy"]).loc[hot].reset_index()
        # 补齐时间轴后再看密度
        n_hours = pd.date_range(df.t.min(), df.t.max(), freq=freq).size
        mean_D = hh.D.sum() / (len(hot) * n_hours)
        zero_ratio = 1 - len(hh) / (len(hot) * n_hours)
        rows.append(dict(网格=name, 时段=freq, 热点网格平均需求=round(mean_D, 2),
                         零值比例=f"{zero_ratio:.0%}", 热点网格订单占比=f"{tot.head(200).sum()/tot.sum():.0%}"))

print(pd.DataFrame(rows).to_string(index=False))
