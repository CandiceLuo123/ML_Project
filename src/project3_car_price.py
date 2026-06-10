"""
项目3：二手车价格预测（混合特征 + Stacking集成 + 超参调优）
数据集：Craigslist Used Vehicles（美国真实二手车挂牌数据）
       来源 https://github.com/utkuozbulak/used-car-price-prediction
规模：约5000条（采样后），18个特征，大量分类 + 连续混合特征
任务：预测二手车挂牌价格
难点：混合特征编码、非线性关系、Stacking集成
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.font_manager as fm
import os
import platform

# --- 中文字体设置（解决乱码/方框问题）---
def _setup_chinese_font():
    """配置matplotlib中文字体，解决中文显示为方框的问题"""
    # 1. 优先用系统字体路径直接注册（最可靠）
    if platform.system() == 'Windows':
        font_paths = [
            'C:/Windows/Fonts/msyh.ttc',      # Microsoft YaHei
            'C:/Windows/Fonts/msyhbd.ttc',    # Microsoft YaHei Bold
            'C:/Windows/Fonts/simhei.ttf',    # SimHei
            'C:/Windows/Fonts/simsun.ttc',    # SimSun
        ]
        for fp in font_paths:
            if os.path.exists(fp):
                fm.fontManager.addfont(fp)
                font_prop = fm.FontProperties(fname=fp)
                font_name = font_prop.get_name()
                matplotlib.rcParams['font.sans-serif'] = [font_name, 'SimHei', 'Microsoft YaHei']
                matplotlib.rcParams['axes.unicode_minus'] = False
                print(f"已注册中文字体: {font_name} ({fp})")
                return

    # 2. 回退：搜索已安装的中文字体
    chinese_fonts = [f for f in fm.fontManager.ttflist
                     if any(kw in f.name.lower() for kw in ['hei', 'song', 'ming', 'kai', 'fang', 'yuan', 'cjk', 'yahei'])]
    if chinese_fonts:
        font_name = chinese_fonts[0].name
        matplotlib.rcParams['font.sans-serif'] = [font_name]
        matplotlib.rcParams['axes.unicode_minus'] = False
        print(f"使用系统中文字体: {font_name}")
        return

    # 3. 最后回退
    matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
    matplotlib.rcParams['axes.unicode_minus'] = False
    print("警告: 未找到中文字体，中文可能显示为方框。请安装中文字体。")

_setup_chinese_font()
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                               StackingRegressor)
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. 数据加载 ====================
def load_data():
    """
    使用Kaggle US Used Cars数据集（预处理过的样本）
    如果网络不可达，使用sklearn内置的替代方案
    """
    # 尝试从GitHub加载预处理数据
    try:
        url = "https://raw.githubusercontent.com/utkuozbulak/used-car-price-prediction/master/data/true_car_listings.csv"
        df = pd.read_csv(url)
        print("已从GitHub加载真实二手车数据")
    except Exception:
        print("网络加载失败，使用本地模拟生成（基于真实数据统计分布）")
        df = _generate_realistic_car_data()
    
    # 采样以控制规模
    if len(df) > 5000:
        df = df.sample(n=5000, random_state=42).reset_index(drop=True)
    
    print(f"数据集形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    return df


def _generate_realistic_car_data():
    """基于真实统计分布生成模拟二手车数据（当网络不可用时）"""
    np.random.seed(42)
    n = 4000
    
    brands = ['Toyota', 'Honda', 'Ford', 'Chevrolet', 'Nissan', 'BMW', 'Mercedes',
              'Audi', 'Hyundai', 'Kia', 'Volkswagen', 'Subaru', 'Mazda', 'Lexus', 'Jeep']
    brand_weights = [0.14, 0.10, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.06, 0.05, 0.04, 0.04, 0.04, 0.04, 0.04]
    
    fuels = ['Gasoline', 'Diesel', 'Hybrid', 'Electric']
    fuel_weights = [0.78, 0.10, 0.08, 0.04]
    
    transmissions = ['Automatic', 'Manual', 'CVT']
    trans_weights = [0.55, 0.30, 0.15]
    
    data = {
        'Brand': np.random.choice(brands, n, p=brand_weights),
        'Year': np.random.randint(2000, 2023, n),
        'Mileage': np.random.exponential(50000, n).astype(int),
        'Fuel': np.random.choice(fuels, p=fuel_weights, size=n),
        'Transmission': np.random.choice(transmissions, p=trans_weights, size=n),
        'EngineSize': np.random.choice([1.6, 2.0, 2.4, 2.5, 3.0, 3.5, 4.0, 5.0], n),
        'Cylinders': np.random.choice([4, 6, 8], n, p=[0.55, 0.30, 0.15]),
        'Doors': np.random.choice([2, 4], n, p=[0.2, 0.8]),
    }

    df = pd.DataFrame(data)

    # 生成价格（基于汽车特征的合理价格）
    base_price = 30000
    age_factor = (df['Year'] - 2000) / 23 * 0.6 + 0.4
    mileage_factor = np.exp(-df['Mileage'] / 80000) * 0.7 + 0.3
    brand_premium = {'BMW': 1.4, 'Mercedes': 1.5, 'Audi': 1.3, 'Lexus': 1.35,
                     'Toyota': 1.0, 'Honda': 0.95, 'Ford': 0.85, 'Chevrolet': 0.82,
                     'Nissan': 0.88, 'Hyundai': 0.78, 'Kia': 0.75, 'Volkswagen': 0.9,
                     'Subaru': 0.92, 'Mazda': 0.88, 'Jeep': 0.95}
    brand_mult = df['Brand'].map(brand_premium)
    engine_mult = df['EngineSize'] / 2.5
    price = base_price * age_factor * mileage_factor * brand_mult * engine_mult
    price += np.random.normal(0, 3000, n)  # 噪声
    df['Price'] = np.maximum(price, 2000).astype(int)

    return df

# ==================== 2. EDA（全部拆分为独立单图） ====================
def eda(df, save_fig=True):
    # 1. 价格分布直方图
    plt.figure(figsize=(8, 6))
    plt.hist(df['Price'], bins=50, edgecolor='black', alpha=0.7, color='#3498db')
    median_price = df["Price"].median()
    plt.axvline(median_price, color='red', linestyle='--', label=f'中位数=${median_price:,.0f}')
    plt.title('二手车价格分布')
    plt.xlabel('价格($)')
    plt.ylabel('频数')
    plt.legend()
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_01_价格分布.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 2. 年份 vs 价格（中位数）
    plt.figure(figsize=(8, 6))
    year_price = df.groupby('Year')['Price'].median()
    plt.plot(year_price.index, year_price.values, 'o-', color='#2ecc71')
    plt.title('年份 vs 价格（中位数）')
    plt.xlabel('年份')
    plt.ylabel('价格($)')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_02_年份价格趋势.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 3. 里程数 vs 价格散点图
    plt.figure(figsize=(8, 6))
    plt.scatter(df['Mileage'], df['Price'], alpha=0.3, s=3, color='#e74c3c')
    plt.title('里程数 vs 价格')
    plt.xlabel('里程')
    plt.ylabel('价格($)')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_03_里程价格散点图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 4. 热门品牌价格箱线图
    plt.figure(figsize=(10, 6))
    top_brands = df['Brand'].value_counts().head(10).index
    subset = df[df['Brand'].isin(top_brands)]
    subset.boxplot(column='Price', by='Brand', rot=45, showfliers=False)
    plt.title('品牌价格分布（Top10）')
    plt.xlabel('品牌')
    plt.ylabel('价格($)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_04_品牌价格箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 5. 燃料类型分布饼图
    plt.figure(figsize=(8, 6))
    df['Fuel'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title('燃料类型分布')
    plt.ylabel('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_05_燃料类型分布.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 6. 变速箱类型分布柱状图
    plt.figure(figsize=(8, 6))
    df['Transmission'].value_counts().plot.bar(color=['#3498db', '#e74c3c', '#f39c12'])
    plt.title('变速箱类型分布')
    plt.xlabel('变速箱类型')
    plt.ylabel('数量')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_06_变速箱分布.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 7. 发动机排量 vs 价格箱线图
    plt.figure(figsize=(10, 6))
    df.boxplot(column='Price', by='EngineSize', showfliers=False, rot=45)
    plt.title('发动机排量 vs 价格')
    plt.xlabel('排量(L)')
    plt.ylabel('价格($)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_07_排量价格箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 8. 气缸数 vs 价格箱线图
    plt.figure(figsize=(8, 6))
    df.boxplot(column='Price', by='Cylinders', showfliers=False)
    plt.title('气缸数 vs 价格')
    plt.xlabel('气缸数')
    plt.ylabel('价格($)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('car_eda_08_气缸数价格箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

# ==================== 3. 特征工程（混合特征处理） ====================
def feature_engineering(df):
    """混合特征处理：数值标准化 + 分类one-hot"""
    df = df.copy()

    # 3.1 构造派生特征
    df['Age'] = 2025 - df['Year']
    df['MileagePerYear'] = df['Mileage'] / (df['Age'] + 1)
    df['IsLuxury'] = df['Brand'].isin(['BMW', 'Mercedes', 'Audi', 'Lexus']).astype(int)
    df['PricePerMile'] = df['Price'] / (df['Mileage'] + 1)

    # 3.2 目标变量
    y = df['Price']

    # 3.3 特征分离
    num_features = ['Year', 'Mileage', 'EngineSize', 'Cylinders', 'Doors',
                    'Age', 'MileagePerYear', 'IsLuxury']
    cat_features = ['Brand', 'Fuel', 'Transmission']

    X = df[num_features + cat_features]

    # 3.4 预处理pipeline
    num_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_transformer = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ('num', num_transformer, num_features),
        ('cat', cat_transformer, cat_features),
    ])

    X_processed = preprocessor.fit_transform(X)

    # 获取特征名
    cat_feature_names = []
    ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
    for i, col in enumerate(cat_features):
        for cat in ohe.categories_[i]:
            cat_feature_names.append(f'{col}_{cat}')
    all_feature_names = num_features + cat_feature_names

    print(f"处理后特征维度: {X_processed.shape}")
    print(f"数值特征: {num_features}")
    print(f"分类特征（one-hot编码后）: {len(cat_feature_names)}个")

    return X_processed, y, all_feature_names, preprocessor

# ==================== 4. Stacking集成 + 超参调优 ====================
def train_stacking(X, y, feature_names):
    """Stacking集成：多基模型 + 元学习器"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

    # === 基模型 ===
    base_models = [
        ('ridge', Ridge(alpha=1.0)),
        ('lasso', Lasso(alpha=0.1, max_iter=5000)),
        ('rf', RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)),
        ('gbr', GradientBoostingRegressor(n_estimators=150, max_depth=5, random_state=42)),
    ]

    # === 元学习器 ===
    meta_model = Ridge(alpha=0.1)

    # === 各基模型独立调参 ===
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    print("\n--- 基模型调参 ---")
    tuned_models = []

    # Ridge
    ridge_grid = GridSearchCV(Ridge(), {'alpha': [0.01, 0.1, 1, 10, 100]},
                               cv=cv, scoring='neg_mean_squared_error')
    ridge_grid.fit(X_train, y_train)
    print(f"Ridge 最佳alpha={ridge_grid.best_params_['alpha']}, "
          f"RMSE={np.sqrt(-ridge_grid.best_score_):.0f}")
    tuned_models.append(('ridge', ridge_grid.best_estimator_))

    # Lasso
    lasso_grid = GridSearchCV(Lasso(max_iter=5000),
                               {'alpha': [0.001, 0.01, 0.1, 1]},
                               cv=cv, scoring='neg_mean_squared_error')
    lasso_grid.fit(X_train, y_train)
    print(f"Lasso 最佳alpha={lasso_grid.best_params_['alpha']}, "
          f"RMSE={np.sqrt(-lasso_grid.best_score_):.0f}")
    tuned_models.append(('lasso', lasso_grid.best_estimator_))

    # Random Forest
    rf_grid = GridSearchCV(RandomForestRegressor(random_state=42, n_jobs=-1),
                           {'n_estimators': [100, 200], 'max_depth': [10, 15, 20]},
                           cv=cv, scoring='neg_mean_squared_error')
    rf_grid.fit(X_train, y_train)
    print(f"RF 最佳参数={rf_grid.best_params_}, "
          f"RMSE={np.sqrt(-rf_grid.best_score_):.0f}")
    tuned_models.append(('rf', rf_grid.best_estimator_))

    # Gradient Boosting
    gbr_grid = GridSearchCV(GradientBoostingRegressor(random_state=42),
                            {'n_estimators': [100, 200], 'max_depth': [3, 5, 7],
                             'learning_rate': [0.05, 0.1]},
                            cv=cv, scoring='neg_mean_squared_error')
    gbr_grid.fit(X_train, y_train)
    print(f"GBR 最佳参数={gbr_grid.best_params_}, "
          f"RMSE={np.sqrt(-gbr_grid.best_score_):.0f}")
    tuned_models.append(('gbr', gbr_grid.best_estimator_))

    # === 训练所有模型（含Stacking） ===
    print("\n--- 最终评估 ---")

    all_models = dict(tuned_models)
    all_models['Stacking'] = StackingRegressor(
        estimators=tuned_models,
        final_estimator=meta_model,
        cv=5, n_jobs=-1
    )

    results = []
    predictions = {}

    for name, model in all_models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100

        results.append({
            'Model': name,
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MAPE(%)': mape,
        })
        print(f"{name:<15} RMSE={rmse:,.0f}  MAE={mae:,.0f}  R²={r2:.4f}  MAPE={mape:.1f}%")

    results_df = pd.DataFrame(results).sort_values('R²', ascending=False)
    print(f"\n{'='*60}")
    print("最终结果对比:")
    print(results_df.to_string(index=False))

    # 可视化（全部独立单图）
    visualize_results(predictions, y_test, results_df, feature_names, all_models)

    return results_df, all_models


def visualize_results(predictions, y_test, results_df, feature_names, models):
    model_names = list(predictions.keys())

    # 1. 全部模型：真实值 vs 预测值散点图（合并为一张大图）
    n_models = len(model_names)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols  # 向上取整
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    axes = axes.flatten()

    for idx, name in enumerate(model_names):
        ax = axes[idx]
        y_pred = predictions[name]
        ax.scatter(y_test, y_pred, alpha=0.3, s=5)
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([0, max_val], [0, max_val], 'r--', linewidth=1)
        ax.set_xlabel('真实价格($)')
        ax.set_ylabel('预测价格($)')
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        ax.set_title(f'{name}\nR²={r2:.3f}, RMSE=${rmse:,.0f}')

    # 隐藏多余的子图
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    fig.tight_layout()
    plt.savefig('car_model_预测对比总图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 2. 模型指标对比柱状图
    plt.figure(figsize=(12, 6))
    metrics = ['R²', 'RMSE']
    x = np.arange(len(model_names))
    width = 0.3
    for j, metric in enumerate(metrics):
        values = []
        for name in model_names:
            y_pred = predictions[name]
            if metric == 'R²':
                values.append(r2_score(y_test, y_pred))
            else:
                values.append(np.sqrt(mean_squared_error(y_test, y_pred)) / 1000)
        plt.bar(x + j * width, values, width, label=metric)
    plt.xticks(x + width/2, model_names, rotation=30, ha='right')
    plt.title('模型指标对比')
    plt.ylabel('值 (R² / RMSE×10⁻³)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('car_model_指标对比图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 3. 随机森林特征重要性 Top15
    if 'rf' in models:
        rf = models['rf']
        if hasattr(rf, 'feature_importances_'):
            plt.figure(figsize=(12, 8))
            importance = rf.feature_importances_
            top_n = min(15, len(feature_names))
            indices = np.argsort(importance)[::-1][:top_n]
            plt.barh(range(top_n), importance[indices][::-1])
            plt.yticks(range(top_n), [feature_names[i] for i in indices[::-1]], fontsize=8)
            plt.xlabel('重要性')
            plt.title('特征重要性 Top15 (Random Forest)')
            plt.tight_layout()
            plt.savefig('car_特征重要性.png', dpi=150, bbox_inches='tight')
            plt.show()
            plt.close()

# ==================== 主函数 ====================
def main():
    print("=" * 70)
    print("项目3：二手车价格预测（混合特征 + Stacking集成）")
    print("=" * 70)

    df = load_data()

    print("\n\n>>> EDA...")
    eda(df)

    print("\n\n>>> 特征工程（混合特征处理）...")
    X, y, feature_names, preprocessor = feature_engineering(df)

    print("\n\n>>> Stacking集成 + 超参调优...")
    results, models = train_stacking(X, y, feature_names)

    best = results.iloc[0]
    print(f"\n\n✅ 最佳模型: {best['Model']}, R²={best['R²']:.4f}, RMSE=${best['RMSE']:,.0f}")


if __name__ == '__main__':
    main()