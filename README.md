# 苏州 15 分钟生活圈 AI 评估与更新系统

本项目面向苏州市新市民租房与城市公共服务评估，基于住宅区与医疗、教育、商业、绿地广场等真实 POI 数据构建 15 分钟生活圈指标。项目使用标准化后的 9 维空间特征训练五分类 MLP 模型，输出住宅区的宜居公平等级、预测概率与个性化更新建议。系统通过 Streamlit 提供交互地图、2km 圈层探查、热力分析、客观星级与设施短板诊断。

## 目录结构

```text
.
├── app.py
├── build_datasets.py
├── calculate_manhattan_distances.py
├── calculate_residential_8d_features.py
├── export_mlp_model.py
├── final_data_process_v5.py
├── step2_AI_model.py
├── step3_relabel.py
├── step4_model_comparison.py
├── step5_pytorch_model.py
├── train_mlp_v2.py
├── train_mlp_v5.py
├── update_final_data.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   ├── 住宅区_最终特征_v2.csv
│   ├── final_mlp_result_v5.csv
│   ├── 医疗设施.csv
│   ├── 教育设施.csv
│   ├── 商业设施.csv
│   └── 绿地广场.csv
└── docs/
```

## 数据字段

### 住宅区最终特征表（`住宅区_最终特征_v2.csv`）

| 字段名 | 含义 | 单位 |
| --- | --- | --- |
| 住宅区名称 | 住宅小区、公寓或别墅区名称 | — |
| 住宅区类型 | 住宅区类型 | — |
| 住宅区经度 | 住宅区经度 | ° |
| 住宅区纬度 | 住宅区纬度 | ° |
| dist_medical | 最近医疗设施距离 | 米 |
| dist_edu | 最近教育设施距离 | 米 |
| dist_biz | 最近商业设施距离 | 米 |
| dist_green | 最近绿地广场距离 | 米 |
| count_medical | 1000 米内医疗设施数量 | 个 |
| count_edu | 1000 米内教育设施数量 | 个 |
| count_biz | 1000 米内商业设施数量 | 个 |
| count_green | 1000 米内绿地广场数量 | 个 |
| count_residential | 1000 米内其他住宅区数量（拥挤度代理） | 个 |
| base_fairness_score | 规则基础公平得分 | 分（0–12） |
| crowding_penalty | 拥挤惩罚扣分 | 分 |
| fairness_score | 最终规则公平得分 | 分（0–12） |
| fairness_label | 五级公平标签（0–4） | — |
| fairness_level | 五级公平等级名称 | — |

### 预测结果表（`final_mlp_result_v5.csv`）

该表包含上表全部基础字段，并增加以下模型与评分字段：

| 字段名 | 含义 | 单位 |
| --- | --- | --- |
| distance_score | 距离得分 | 分（0–8） |
| quantity_score | 数量得分 | 分（0–4） |
| predicted_label | MLP 预测五级标签（0–4） | — |
| predicted_level | MLP 预测等级名称 | — |
| predicted_probability | 预测类别的最高概率 | 0–1 |
| prob_0 | 极度剥夺类别概率 | 0–1 |
| prob_1 | 高剥夺类别概率 | 0–1 |
| prob_2 | 中等公平类别概率 | 0–1 |
| prob_3 | 较高公平类别概率 | 0–1 |
| prob_4 | 极高公平类别概率 | 0–1 |

### POI 设施表

`data/` 下的 `医疗设施.csv`、`教育设施.csv`、`商业设施.csv`、`绿地广场.csv` 会在 `app.py` 运行时合并为 `all_pois`。

| 字段名 | 含义 | 单位 |
| --- | --- | --- |
| 名称 | 设施或 POI 名称 | — |
| 类型 | 设施细分类别 | — |
| 经度 | POI 经度 | ° |
| 纬度 | POI 纬度 | ° |

## 运行方法

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`app.py` 使用同级目录下的 CSV 与模型文件；本地运行时，请将 `data/` 中的 6 个 CSV 保持原文件名复制到 `app.py` 同级目录。模型文件准备完成后执行：

```powershell
streamlit run app.py
```

## 模型指标

| 指标 | 数值 |
| --- | --- |
| Accuracy（准确率） | 96.45% |
| Macro-F1 | 0.9527 |

模型结构为 `StandardScaler + MLPClassifier`，三层隐藏层 `(128, 64, 32)`，结合类别平衡与 SMOTE 过采样训练。

## 数据与模型说明

- 上传副本仅包含处理后的 CSV 数据、训练与数据处理脚本，不包含原始爬虫缓存和中间缓存。
- `models/` 下的 `.pkl` 未上传，运行 `step2_AI_model.py` 可重新生成模型文件。当前网页版 V5 模型由 `train_mlp_v5.py` 生成 `scaler_v5.pkl` 与 `mlp_v5.pkl`，并输出 `final_mlp_result_v5.csv`。
- `data/` 中全部 CSV 均为 UTF-8 with BOM 编码，文件名与原项目保持一致。
- `docs/` 用于存放界面截图，当前保留为空目录。

## 截图占位

<!-- 截图占位 1：五色散点图 / 热力图界面截图，上传至 docs/ -->

<!-- 截图占位 2：模型指标或 GIS 分析结果截图，上传至 docs/ -->
