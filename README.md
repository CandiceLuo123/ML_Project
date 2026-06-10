# 机器学习项目集合

一套完整的、生产级别的机器学习项目示例，涵盖**不平衡分类、多分类、回归预测**等核心任务。每个项目都包含从数据探索、特征工程、模型训练到结果可视化的完整工作流。

---

## 项目概览

本仓库包含3个机器学习项目：

| 项目 | 任务类型 | 数据规模 | 核心技术 | 
|------|--------|--------|--------|------|
| **Project 1: 电信客户流失预测** | 二分类（不平衡） | 7,043 × 21 | SMOTE + GridSearchCV | 
| **Project 2: 葡萄酒质量分类** | 多分类 | 6,497 × 15 | 特征选择 + 集成模型 | 
| **Project 3: 二手车价格预测** | 回归 | ~5,000 × 18 | Stacking + 混合特征 | 

---

## 项目详情

### Project 1: 电信客户流失预测

**数据集**: [IBM Telco Customer Churn](https://github.com/plotly/datasets/blob/master/telco-customer-churn-by-IBM.csv)

**目标**: 预测客户是否会流失（Churn），应对18.7%的严重数据不平衡

**关键特征**:
- 7,043条客户记录
- 21个特征（人口统计 + 服务使用情况）
- **严重不平衡**: 流失率仅18.7%

**核心技术方案**:
```
数据清洗 → EDA分析 → 特征工程
  ↓
SMOTE过采样平衡
  ↓
GridSearchCV超参调优
  ↓
Logistic Regression / Random Forest / Gradient Boosting
  ↓
ROC曲线 + Precision-Recall曲线 + 混淆矩阵
```

**输出指标**: Accuracy, Precision, Recall, F1-Score, AUC-ROC

**关键图表**:
- `eda_01_流失率饼图.png` - 类别分布
- `eda_02_合同类型流失率.png` - 特征分析
- `model_01_ROC曲线.png` - 模型对比
- `model_04_特征重要性.png` - 特征排名

---

### Project 2: 葡萄酒质量分类

**数据集**: [UCI Wine Quality](https://archive.ics.uci.edu/ml/datasets/Wine+Quality)

**目标**: 根据11项理化指标预测葡萄酒质量评分（3-8分，6个类别）

**关键特征**:
- 红葡萄酒: 1,599条 + 白葡萄酒: 4,898条 = **6,497条**
- 11个理化指标（酸度、酒精度、硫酸盐等）
- **极端不平衡**: 评分5-6占样本的80%

**核心技术方案**:
```
多源数据合并 → EDA（红/白酒对比）→ 特征工程
  ↓
SelectKBest特征选择 + RFECV递归消除
  ↓
5个模型训练 (LR / RF / GB / SVM / ExtraTrees)
  ↓
Weighted F1-Score评估
  ↓
特征重要性综合分析（RF + ET + RFECV）
```

**输出指标**: Accuracy, F1 (Weighted), 混淆矩阵

**核心亮点**:
- ✅ 多源数据融合（红+白葡萄酒）
- ✅ 特征选择三位一体（SelectKBest + RFECV + 重要性排名）
- ✅ 多模型对比（5个算法）

**关键图表**:
- `wine_eda_08_特征相关性热力图.png` - 特征关系
- `wine_model_1_Random_Forest_混淆矩阵.png` - 预测效果
- `wine_model_特征重要性.png` - Top特征

---

### Project 3: 二手车价格预测

**数据集**: [Craigslist Used Vehicles](https://github.com/utkuozbulak/used-car-price-prediction)

**目标**: 预测二手车挂牌价格（回归问题）

**关键特征**:
- ~5,000条二手车数据
- 18个特征（**混合类型**: 品牌、年份、里程、燃油类型等）
- **连续+分类混合**: 数值特征 + 18个品牌 + 4种燃油 + 3种变速箱

**核心技术方案**:
```
网络加载 + 本地备用生成 → EDA（8张独立图表）→ 混合特征处理
  ↓
ColumnTransformer: 数值特征标准化 + 分类特征One-Hot编码
  ↓
Stacking集成学习:
  - 基模型: Ridge / Lasso / RF / GBR（各自GridSearchCV调优）
  - 元学习器: Ridge回归
  ↓
RMSE / MAE / R² / MAPE综合评估
```

**输出指标**: R², RMSE, MAE, MAPE(%)

**核心亮点**:
- ✅ 混合特征处理（数值+分类）
- ✅ **Stacking集成**: 4个基模型 + 元学习器
- ✅ 完整的超参调优（每个基模型独立GridSearchCV）
- ✅ 网络加载+本地备用（鲁棒性强）

**关键图表**:
- `car_eda_01_价格分布.png` - 目标变量分布
- `car_model_预测对比总图.png` - 6个模型对比
- `car_特征重要性.png` - Top15特征

---

## 文件结构

```
ML_Project/
├── README.md                          # 本文件
├── requirements.txt                   # 项目依赖
├── data/                              # 数据目录（可选，自动下载）
│   ├── telco_churn.csv
│   ├── wine_quality_red.csv
│   ├── wine_quality_white.csv
│   └── car_listings.csv
│
└── src/                               # 源代码
    ├── __init__.py
    ├── utils.py                       # 公共工具函数
    ├── project1_churn.py              # 项目1：客户流失预测
    ├── project2_wine.py               # 项目2：葡萄酒质量分类
    └── project3_car_price.py          # 项目3：二手车价格预测

# 运行后生成的输出（自动保存在当前目录）
outputs/
├── eda_*.png                          # EDA图表
├── wine_eda_*.png
├── wine_model_*.png
├── car_eda_*.png
├── car_model_*.png
└── *.csv                              # 结果表格（如需导出）
```

---

## 快速开始

### 1. 环境配置

#### **方法A: pip**
```bash
# 克隆项目
cd e:\机器学习项目\ML_Project

# 创建虚拟环境（推荐）
python -m venv .venv
.venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

#### **方法B: conda**
```bash
conda create -n ml_project python=3.9
conda activate ml_project
pip install -r requirements.txt
```

### 2. 运行单个项目

```bash
# 项目1：电信客户流失预测
python src/project1_churn.py

# 项目2：葡萄酒质量分类
python src/project2_wine.py

# 项目3：二手车价格预测
python src/project3_car_price.py
```
---

##  依赖包

| 包名 | 用途 | 版本 |
|------|------|------|
| `numpy` | 数值计算 | ≥1.24.0 |
| `pandas` | 数据处理 | ≥2.0.0 |
| `scikit-learn` | 机器学习算法 | ≥1.2.0 |
| `imbalanced-learn` | 不平衡数据处理(SMOTE) | ≥0.11.0 |
| `matplotlib` | 绘图库 | ≥3.7.0 |
| `seaborn` | 统计可视化 | ≥0.12.0 |
| `scipy` | 科学计算 | ≥1.10.0 |

完整依赖见 [requirements.txt](requirements.txt)

---

##  核心技术栈

### 数据处理
- ✅ 缺失值处理（fillna, SimpleImputer）
- ✅ 特征缩放（StandardScaler）
- ✅ 特征编码（LabelEncoder, OneHotEncoder）
- ✅ 特征构造（派生特征）

### 不平衡处理
- ✅ SMOTE过采样（Project 1）
- ✅ 分层抽样（stratify）
- ✅ class_weight平衡（Random Forest）
- ✅ Weighted F1评估

### 特征选择
- ✅ SelectKBest (ANOVA F值)
- ✅ RFECV (递归特征消除交叉验证)
- ✅ 树模型特征重要性
- ✅ 特征相关性热力图

### 超参调优
- ✅ GridSearchCV (穷举搜索)
- ✅ StratifiedKFold (分层交叉验证)
- ✅ 多指标评估 (不同任务不同指标)

### 集成学习
- ✅ Random Forest (Bagging)
- ✅ Gradient Boosting (Boosting)
- ✅ **Stacking (Project 3)**
- ✅ ExtraTrees (极端随机树)

### 评估指标
| 任务类型 | 指标 | 使用场景 |
|--------|------|--------|
| 二分类 | AUC, F1, Recall | Project 1：重点关注召回率（识别流失客户） |
| 多分类 | Weighted F1, 混淆矩阵 | Project 2：处理极度不平衡 |
| 回归 | R², RMSE, MAE, MAPE | Project 3：价格预测 |

---

## 推荐阅读

- [scikit-learn文档](https://scikit-learn.org/stable/)
- [imbalanced-learn SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html)
- [Stacking Ensemble Learning](https://machinelearningmastery.com/stacking-ensemble-machine-learning-with-python/)
- [Feature Selection Techniques](https://towardsdatascience.com/feature-selection-techniques-in-machine-learning-with-python-f24e7da3f36e)

---

## 贡献指南

欢迎改进！可以：
- 提交新的项目案例
- 改进EDA可视化
- 添加更多算法对比
- 优化超参搜索

---

##  许可证

本项目使用MIT许可证。数据集各有其所有者许可，详见各项目的数据源。

---

##  联系方式

- 📧 Email: [2727822993@qq.com]
- 🔗 GitHub: [https://github.com/CandiceLuo123]

---


**最后更新**: 2026-06-10  
**Python版本**: 3.9+  
**维护状态**:  活跃维护中
