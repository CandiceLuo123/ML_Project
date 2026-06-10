"""
项目2：葡萄酒质量分类（多分类 + 特征选择 + 高级集成）
数据集：UCI Wine Quality（葡萄牙Vinho Verde真实理化检测数据）
       红葡萄酒 1599条 + 白葡萄酒 4898条 = 6497条
来源：https://archive.ics.uci.edu/ml/datasets/Wine+Quality
任务：根据11项理化指标预测葡萄酒质量评分（3-8分，多分类）
难点：类别不平衡（极端分样本极少）、特征冗余
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
from sklearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')


# ==================== 1. 数据加载 ====================
def load_data():
    """加载红/白葡萄酒数据并合并"""
    url_red = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    url_white = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"

    df_red = pd.read_csv(url_red, sep=';')
    df_white = pd.read_csv(url_white, sep=';')

    df_red['type'] = 'red'
    df_white['type'] = 'white'

    df = pd.concat([df_red, df_white], ignore_index=True)

    # 质量分布（0-10 → 3-8）
    print(f"合并数据集: {df.shape[0]} 条, {df.shape[1]} 列")
    print(f"\n质量评分分布:")
    print(df['quality'].value_counts().sort_index())
    print(f"\n红/白葡萄酒比例:\n{df['type'].value_counts()}")

    return df


# ==================== 2. EDA（全部拆分为独立单图） ====================
def eda(df, save_fig=True):
    # 1. 质量评分分布柱状图
    plt.figure(figsize=(8, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, 6))
    df['quality'].value_counts().sort_index().plot.bar(color=colors)
    plt.title('葡萄酒质量评分分布（极不均匀）')
    plt.xlabel('质量评分')
    plt.ylabel('样本数量')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_01_质量分布.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 2. 红/白葡萄酒质量分布对比直方图
    plt.figure(figsize=(8, 6))
    for wine_type, color in [('red', '#8B0000'), ('white', '#FFD700')]:
        subset = df[df['type'] == wine_type]['quality']
        plt.hist(subset, bins=6, alpha=0.6, color=color, label=wine_type)
    plt.title('红/白葡萄酒质量分布对比')
    plt.xlabel('质量评分')
    plt.ylabel('样本数量')
    plt.legend()
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_02_红白酒质量对比.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 3. 单个特征箱线图：alcohol vs 质量
    plt.figure(figsize=(8, 6))
    df.boxplot(column='alcohol', by='quality', showfliers=False)
    plt.title('酒精含量 (alcohol) 与质量评分的关系')
    plt.xlabel('质量评分')
    plt.ylabel('酒精含量 (%)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_03_alcohol箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 4. volatile acidity vs 质量
    plt.figure(figsize=(8, 6))
    df.boxplot(column='volatile acidity', by='quality', showfliers=False)
    plt.title('挥发性酸 (volatile acidity) 与质量评分的关系')
    plt.xlabel('质量评分')
    plt.ylabel('挥发性酸含量 (g/dm³)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_04_volatile_acidity箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 5. sulphates vs 质量
    plt.figure(figsize=(8, 6))
    df.boxplot(column='sulphates', by='quality', showfliers=False)
    plt.title('硫酸盐 (sulphates) 与质量评分的关系')
    plt.xlabel('质量评分')
    plt.ylabel('硫酸盐含量 (g/dm³)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_05_sulphates箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 6. citric acid vs 质量
    plt.figure(figsize=(8, 6))
    df.boxplot(column='citric acid', by='quality', showfliers=False)
    plt.title('柠檬酸 (citric acid) 与质量评分的关系')
    plt.xlabel('质量评分')
    plt.ylabel('柠檬酸含量 (g/dm³)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_06_citric_acid箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 7. density vs 质量
    plt.figure(figsize=(8, 6))
    df.boxplot(column='density', by='quality', showfliers=False)
    plt.title('密度 (density) 与质量评分的关系')
    plt.xlabel('质量评分')
    plt.ylabel('密度 (g/cm³)')
    plt.suptitle('')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_07_density箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 8. 特征相关性热力图
    plt.figure(figsize=(12, 10))
    corr = df.drop(['type', 'quality'], axis=1).corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f',
                square=True, linewidths=0.5)
    plt.title('葡萄酒理化特征相关性矩阵（红色=正相关，蓝色=负相关）')
    plt.xlabel('特征')
    plt.ylabel('特征')
    plt.tight_layout()
    if save_fig:
        plt.savefig('wine_eda_08_特征相关性热力图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()


# ==================== 3. 特征工程 + 特征选择 ====================
def feature_engineering(df, n_features=8):
    """特征工程 + SelectKBest + RFECV特征选择"""
    df = df.copy()

    # 3.1 构造派生特征
    df['total_acidity'] = df['fixed acidity'] + df['volatile acidity'] + df['citric acid']
    df['free_so2_ratio'] = df['free sulfur dioxide'] / (df['total sulfur dioxide'] + 1)
    df['sugar_alcohol_ratio'] = df['residual sugar'] / (df['alcohol'] + 0.1)
    df['acid_density'] = df['fixed acidity'] * df['density']

    # 3.2 编码酒类型
    df['type_enc'] = (df['type'] == 'white').astype(int)

    # 3.3 准备特征和目标
    feature_cols = [c for c in df.columns if c not in ['quality', 'type']]
    X = df[feature_cols]
    y = df['quality']

    # 3.4 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    # 3.5 特征选择（ANOVA F值）
    selector = SelectKBest(score_func=f_classif, k=n_features)
    X_selected = selector.fit_transform(X_scaled, y)
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_cols[i] for i in selected_indices]

    # 特征选择得分
    scores = pd.DataFrame({
        'Feature': feature_cols,
        'F-Score': selector.scores_
    }).sort_values('F-Score', ascending=False)

    print(f"\n特征选择（SelectKBest, k={n_features}）:")
    print(scores.to_string(index=False))
    print(f"\n选中特征: {selected_features}")

    return X_scaled, X_selected, y, feature_cols, selected_features, scaler


# ==================== 4. 多模型训练 ====================
def train_models(X, y, feature_names, cv_splits=5):
    """多模型训练——含超参搜索"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    print(f"类别数: {len(np.unique(y))}, 类别分布: {np.bincount(y_train)}")

    # 定义模型
    models = {
        'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Extra Trees': ExtraTreesClassifier(random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(max_iter=3000, random_state=42,
                                                  multi_class='multinomial'),
        'SVM (RBF)': SVC(kernel='rbf', random_state=42),
    }

    # 超参网格
    param_grids = {
        'Random Forest': {
            'n_estimators': [150, 250],
            'max_depth': [10, 15, 20],
            'min_samples_split': [5, 10],
        },
        'Gradient Boosting': {
            'n_estimators': [150, 250],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1],
        },
        'Extra Trees': {
            'n_estimators': [150, 250],
            'max_depth': [12, 18],
            'min_samples_split': [5, 10],
        },
        'Logistic Regression': {
            'C': [0.1, 1, 10],
            'solver': ['lbfgs', 'saga'],
        },
        'SVM (RBF)': {
            'C': [1, 10],
            'gamma': ['scale', 'auto'],
        },
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    results = []
    best_models = {}
    predictions = {}

    for name, model in models.items():
        print(f"\n{'=' * 50}")
        print(f"训练 {name} (GridSearchCV)")

        if name in param_grids:
            grid = GridSearchCV(model, param_grids[name], cv=cv,
                                scoring='f1_weighted', n_jobs=-1)
            grid.fit(X_train, y_train)
            best_model = grid.best_estimator_
            print(f"最佳参数: {grid.best_params_}")
        else:
            best_model = model
            best_model.fit(X_train, y_train)

        y_pred = best_model.predict(X_test)
        predictions[name] = y_pred

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')

        results.append({
            'Model': name,
            'Accuracy': acc,
            'F1 (Weighted)': f1,
        })
        print(f"准确率: {acc:.4f}, F1 (Weighted): {f1:.4f}")
        best_models[name] = best_model

    results_df = pd.DataFrame(results).sort_values('F1 (Weighted)', ascending=False)
    print(f"\n{'=' * 60}")
    print("模型对比结果:")
    print(results_df.to_string(index=False))

    # 逐个绘制混淆矩阵 + 特征重要性（独立图片）
    visualize_results(best_models, predictions, X_test, y_test, results_df, feature_names)

    return results_df, best_models


def visualize_results(models, predictions, X_test, y_test, results_df, feature_names):
    # 1. 逐个模型混淆矩阵（独立图片）
    for idx, (name, model) in enumerate(models.items()):
        plt.figure(figsize=(8, 6))
        y_pred = predictions[name]
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=sorted(np.unique(y_test)),
                    yticklabels=sorted(np.unique(y_test)))
        f1_val = f1_score(y_test, y_pred, average="weighted")
        plt.title(f'{name} 混淆矩阵\nF1={f1_val:.3f}')
        plt.xlabel('预测')
        plt.ylabel('真实')
        plt.tight_layout()
        plt.savefig(f'wine_model_{idx + 1}_{name}_混淆矩阵.png', dpi=150, bbox_inches='tight')
        plt.show()
        plt.close()

    # 2. 最优模型特征重要性（独立图片）
    best_name = results_df.iloc[0]['Model']
    best_model = models[best_name]
    if hasattr(best_model, 'feature_importances_'):
        plt.figure(figsize=(12, 9))
        importance = best_model.feature_importances_
        indices = np.argsort(importance)[::-1]
        plt.barh(range(len(feature_names)), importance[indices][::-1])
        plt.yticks(range(len(feature_names)), [feature_names[i] for i in indices[::-1]])
        plt.title(f'最佳模型 ({best_name}) 特征重要性排名')
        plt.xlabel('特征重要性得分')
        plt.ylabel('特征名称')
        plt.tight_layout()
        plt.savefig('wine_model_特征重要性.png', dpi=150, bbox_inches='tight')
        plt.show()
        plt.close()


# ==================== 特征重要性综合分析 ====================
def feature_importance_analysis(X, y, feature_names):
    """多方法特征重要性交叉验证"""
    # 方法1: Random Forest特征重要性
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X, y)
    rf_importance = rf.feature_importances_

    # 方法2: Extra Trees特征重要性
    et = ExtraTreesClassifier(n_estimators=200, random_state=42)
    et.fit(X, y)
    et_importance = et.feature_importances_

    # 方法3: RFECV（递归特征消除）
    print("\n运行RFECV特征选择（可能需要几分钟）...")
    rfecv = RFECV(estimator=RandomForestClassifier(n_estimators=100, random_state=42),
                  step=1, cv=3, scoring='f1_weighted', n_jobs=-1)
    rfecv.fit(X, y)

    # 综合排名
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'RF Importance': rf_importance,
        'ET Importance': et_importance,
    })
    importance_df['Mean Importance'] = (importance_df['RF Importance'] + importance_df['ET Importance']) / 2
    importance_df = importance_df.sort_values('Mean Importance', ascending=False)

    print(f"\n综合特征重要性 Top12:")
    print(importance_df.head(12).to_string(index=False))
    print(f"\nRFECV最优特征数: {rfecv.n_features_}")
    print(f"RFECV选中: {[feature_names[i] for i in range(len(feature_names)) if rfecv.support_[i]]}")

    return importance_df


# ==================== 主函数 ====================
def main():
    print("=" * 70)
    print("项目2：葡萄酒质量分类（多分类 + 特征选择）")
    print("=" * 70)

    df = load_data()

    print("\n\n>>> EDA...")
    eda(df)

    print("\n\n>>> 特征工程 + 特征选择...")
    X_scaled, X_selected, y, all_features, selected_features, scaler = feature_engineering(df)

    print("\n\n>>> 特征重要性综合分析...")
    importance_df = feature_importance_analysis(X_scaled, y, all_features)

    print("\n\n>>> 多模型训练...")
    results, models = train_models(X_scaled, y, all_features)

    best = results.iloc[0]
    print(f"\n\n✅ 最佳模型: {best['Model']}, F1 (Weighted): {best['F1 (Weighted)']:.4f}")


if __name__ == '__main__':
    main()