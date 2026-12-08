# 基于众包感知与用户激励的共享单车动态供需平衡系统

移动计算导论课程项目。

## 快速开始

```bash
pip install -r requirements.txt

# 1. 数据预处理 + 网格化
python 01_aggregate.py
python 02b_scan.py          # 参数扫描（可选）
python 02_hotspot.py

# 2. 仿真实验（按顺序）
python 04_train_shock.py    # 带独立需求冲击的基线
python 05_peak.py           # 高峰/平峰分组
python 06_coverage.py       # 覆盖率 × 校正策略对比
python 07_scale.py          # 隐式需求规模敏感性
```

## 文件结构

- `论文.md` —— 课程论文
- `exp_common.py` —— 公共模块（数据加载、未满足需求合成、特征构建）
- `01_*.py` ~ `07_*.py` —— 七组实验脚本
- `fig-*.png` —— 论文引用的实验图
- `requirements.txt` —— Python 依赖

## 数据集

实验采用摩拜单车（Mobike）2016 年 8 月上海骑行数据集的公开采样版，可从 `ArtemisLiu/Mobike-visualization-in-Shanghai` 仓库获取。因版权与体积原因，原始数据未包含在本仓库内。
