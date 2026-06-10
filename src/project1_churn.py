"""
项目1：电信客户流失预测（不平衡二分类 + SMOTE + GridSearchCV）
数据集：IBM Telco Customer Churn（真实商业数据）
       来源 https://github.com/plotly/datasets/blob/master/telco-customer-churn-by-IBM.csv
规模：7043条记录 × 21个特征
任务：预测客户是否流失（Churn），仅有18.7%流失率 → 严重不平衡
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix, classification_report,
                              roc_curve, precision_recall_curve)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. 数据加载 ====================
def load_data():
    url = "https://raw.githubusercontent.com/plotly/datasets/master/telco-customer-churn-by-IBM.csv"
    df = pd.read_csv(url)
    print(f"数据集形状: {df.shape}")
    print(f"\n列名及类型:\n{df.dtypes}")
    print(f"\nChurn分布:\n{df['Churn'].value_counts()}")
    print(f"流失率: {df['Churn'].value_counts(normalize=True)['Yes']:.2%}")
    return df

# ==================== 2. EDA - 高级探索（拆分为单张独立图片 + 修复TotalCharges空值） ====================
def eda(df, save_fig=True):
    # ========== 关键修复：EDA阶段先清洗TotalCharges ==========
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    """深入EDA：每个图表单独生成一张图"""
    # 1. 客户流失率饼图
    plt.figure(figsize=(8, 6))
    colors = ['#2ecc71', '#e74c3c']
    df['Churn'].value_counts().plot.pie(autopct='%1.1f%%', colors=colors,
                                         labels=['留存', '流失'], explode=(0, 0.05))
    plt.title('客户流失率分布（严重不平衡）', fontsize=12)
    if save_fig:
        plt.savefig('eda_01_流失率饼图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 2. 合同类型 vs 流失率
    plt.figure(figsize=(8, 6))
    churn_rate = df.groupby('Contract')['Churn'].apply(
        lambda x: (x == 'Yes').mean()).sort_values(ascending=False)
    churn_rate.plot.bar(color=['#e74c3c', '#f39c12', '#2ecc71'])
    plt.title('合同类型 → 流失率', fontsize=12)
    plt.xlabel('合同类型')
    plt.ylabel('流失率')
    overall_churn = df['Churn'].value_counts(normalize=True)['Yes']
    plt.axhline(overall_churn, color='black', linestyle='--', label='整体均值')
    plt.legend()
    if save_fig:
        plt.savefig('eda_02_合同类型流失率.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 3. 在网时长分布（按流失状态）
    plt.figure(figsize=(8, 6))
    for churn_val, color, label in [('No', '#2ecc71', '留存'), ('Yes', '#e74c3c', '流失')]:
        subset = df[df['Churn'] == churn_val]['tenure']
        plt.hist(subset, bins=30, alpha=0.6, color=color, label=label)
    plt.title('在网时长分布（按流失状态）')
    plt.xlabel('tenure（月）')
    plt.ylabel('频数')
    plt.legend()
    if save_fig:
        plt.savefig('eda_03_在网时长分布.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 4. 月消费额分布（按流失状态）
    plt.figure(figsize=(8, 6))
    for churn_val, color, label in [('No', '#2ecc71', '留存'), ('Yes', '#e74c3c', '流失')]:
        subset = df[df['Churn'] == churn_val]['MonthlyCharges']
        plt.hist(subset, bins=30, alpha=0.6, color=color, label=label)
    plt.title('月消费额分布（按流失状态）')
    plt.xlabel('月消费额（$）')
    plt.ylabel('频数')
    plt.legend()
    if save_fig:
        plt.savefig('eda_04_月消费额分布.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 5. 增值服务缺失 → 流失率
    plt.figure(figsize=(10, 8))
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                     'TechSupport', 'StreamingTV', 'StreamingMovies']
    rates = {}
    for col in service_cols:
        for val in ['Yes', 'No', 'No internet service']:
            subset = df[df[col] == val]
            if len(subset) > 0:
                key = f"{col[:6]}\n{val[:6]}"
                rates[key] = (subset['Churn'] == 'Yes').mean()
    top_rates = dict(sorted(rates.items(), key=lambda x: x[1], reverse=True)[:12])
    plt.barh(list(top_rates.keys()), list(top_rates.values()))
    plt.xlabel('流失率')
    plt.ylabel('增值服务类别')
    plt.title('增值服务缺失 → 高流失率')
    if save_fig:
        plt.savefig('eda_05_增值服务流失率.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 6. 付款方式 → 流失率
    plt.figure(figsize=(8, 6))
    pay_rates = df.groupby('PaymentMethod')['Churn'].apply(
        lambda x: (x == 'Yes').mean()).sort_values()
    pay_rates.plot.barh(color='#3498db')
    plt.xlabel('流失率')
    plt.ylabel('付款方式')
    plt.title('付款方式 → 流失率')
    if save_fig:
        plt.savefig('eda_06_付款方式流失率.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 7. 数值特征相关性热图（现在TotalCharges已转为数值，不再报错）
    plt.figure(figsize=(7, 6))
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('数值特征相关性')
    if save_fig:
        plt.savefig('eda_07_特征相关性热图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 8. 月费箱线图（按流失）
    plt.figure(figsize=(7, 6))
    df.boxplot(column='MonthlyCharges', by='Churn')
    plt.title('月费箱线图（按流失）')
    plt.xlabel('流失状态')
    plt.ylabel('月消费额（$）')
    plt.suptitle('')
    if save_fig:
        plt.savefig('eda_08_月费箱线图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

# ==================== 3. 特征工程 ====================
def feature_engineering(df):
    """特征工程：编码 + 特征构造"""
    df = df.copy()

    # 3.1 TotalCharges处理：存在空字符串
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # 3.2 构造新特征
    df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)  # +1避免除以0
    df['TenureGroup'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72],
                                labels=['0-1年', '1-2年', '2-4年', '4-6年+'])
    df['ChargePerService'] = df['MonthlyCharges'] / (df['tenure'] + 1)

    # 3.3 确定特征类型
    # 数值特征
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges',
                'AvgMonthlyCharge', 'ChargePerService']
    # 需要编码的分类特征
    cat_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
                'MultipleLines', 'InternetService', 'OnlineSecurity',
                'OnlineBackup', 'DeviceProtection', 'TechSupport',
                'StreamingTV', 'StreamingMovies', 'Contract',
                'PaperlessBilling', 'PaymentMethod', 'TenureGroup']

    # 3.4 移除无用列
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    # 3.5 编码分类变量
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    # 3.6 目标变量编码
    df['Churn_enc'] = (df['Churn'] == 'Yes').astype(int)

    # 特征列
    feature_cols = num_cols + [c + '_enc' for c in cat_cols]
    X = df[feature_cols]
    y = df['Churn_enc']

    print(f"特征维度: {X.shape}")
    print(f"正样本比例: {y.mean():.2%}")

    return X, y, feature_cols

# ==================== 4. 模型训练（含SMOTE + GridSearchCV） ====================
def train_with_smote_and_tuning(X, y, feature_cols):
    """带SMOTE平衡 + GridSearchCV调参的完整训练"""
    # 划分（保持分层）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"训练集: {X_train.shape[0]}, 测试集: {X_test.shape[0]}")
    print(f"训练集正样本率: {y_train.mean():.2%}")

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # === 定义模型与参数字典 ===
    models_params = {
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=2000, random_state=42),
            'params': {
                'classifier__C': [0.01, 0.1, 1, 10],
                'classifier__class_weight': ['balanced', None],
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42, n_jobs=-1),
            'params': {
                'classifier__n_estimators': [100, 200],
                'classifier__max_depth': [8, 12, 16],
                'classifier__min_samples_split': [5, 10],
                'classifier__class_weight': ['balanced', 'balanced_subsample'],
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'classifier__n_estimators': [100, 200],
                'classifier__max_depth': [3, 5, 7],
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__subsample': [0.8, 1.0],
            }
        },
    }

    results = []
    best_models = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, config in models_params.items():
        print(f"\n{'='*60}")
        print(f"训练 {name} (含SMOTE + GridSearchCV)")
        print(f"{'='*60}")

        # 构建Pipeline: SMOTE → 模型
        pipeline = ImbPipeline([
            ('smote', SMOTE(random_state=42)),
            ('classifier', config['model']),
        ])

        # GridSearchCV
        grid = GridSearchCV(
            pipeline, config['params'], cv=cv,
            scoring='roc_auc', n_jobs=-1, verbose=0
        )
        grid.fit(X_train_scaled, y_train)

        print(f"最佳参数: {grid.best_params_}")
        print(f"最佳CV AUC: {grid.best_score_:.4f}")

        # 测试集评估
        best_model = grid.best_estimator_
        y_pred = best_model.predict(X_test_scaled)
        y_prob = best_model.predict_proba(X_test_scaled)[:, 1]

        # 多指标评估
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            'Model': name,
            'Best Params': str(grid.best_params_),
            'CV AUC': grid.best_score_,
            'Test AUC': auc,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1 Score': f1,
            'TN': cm[0][0], 'FP': cm[0][1],
            'FN': cm[1][0], 'TP': cm[1][1],
        })

        print(f"混淆矩阵: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")
        print(f"准确率: {acc:.4f}, 精确率: {prec:.4f}, 召回率: {rec:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}")

        best_models[name] = (best_model, y_prob)

    # 结果对比表
    results_df = pd.DataFrame(results).sort_values('F1 Score', ascending=False)
    print(f"\n{'='*70}")
    print("模型对比（含SMOTE + GridSearchCV）:")
    print(results_df[['Model', 'CV AUC', 'Test AUC', 'F1 Score', 'Recall', 'Precision']].to_string(index=False))

    # 结果可视化（每张图独立）
    visualize_results(best_models, y_test, results_df, feature_cols)

    return results_df, best_models


def visualize_results(best_models, y_test, results_df, feature_cols):
    """模型结果可视化：每张图单独保存、单独展示"""
    # 1. ROC曲线
    plt.figure(figsize=(8, 6))
    for name, (model, y_prob) in best_models.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title('ROC曲线（含SMOTE）')
    plt.legend()
    plt.savefig('model_01_ROC曲线.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 2. Precision-Recall曲线
    plt.figure(figsize=(8, 6))
    for name, (model, y_prob) in best_models.items():
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(recall, precision, label=name)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall曲线')
    plt.legend()
    plt.savefig('model_02_PR曲线.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 3. 关键指标对比柱状图
    plt.figure(figsize=(10, 6))
    metrics = ['F1 Score', 'Recall', 'Precision', 'Test AUC']
    x = np.arange(len(metrics))
    width = 0.25
    for i, name in enumerate(results_df['Model']):
        values = [results_df[results_df['Model'] == name][m].values[0] for m in metrics]
        plt.bar(x + i * width, values, width, label=name)
    plt.xticks(x + width, metrics)
    plt.ylabel('分数')
    plt.title('关键指标对比')
    plt.legend()
    plt.ylim(0.6, 1.0)
    plt.savefig('model_03_指标对比柱状图.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close()

    # 4. 最佳模型特征重要性 Top15
    plt.figure(figsize=(12, 8))
    best_name = results_df.iloc[0]['Model']
    best_model = best_models[best_name][0]
    # 获取分类器（跳过SMOTE）
    if hasattr(best_model, 'named_steps'):
        clf = best_model.named_steps['classifier']
    else:
        clf = best_model
    if hasattr(clf, 'feature_importances_'):
        importance = clf.feature_importances_
        top_n = 15
        indices = np.argsort(importance)[::-1][:top_n]
        plt.barh(range(top_n), importance[indices][::-1])
        plt.yticks(range(top_n), [feature_cols[i] for i in indices[::-1]])
        plt.xlabel('重要性')
        plt.title(f'{best_name} 特征重要性 Top{top_n}')
        plt.savefig('model_04_特征重要性.png', dpi=150, bbox_inches='tight')
        plt.show()
        plt.close()

# ==================== 主函数 ====================
def main():
    print("=" * 70)
    print("项目1：电信客户流失预测（不平衡分类 + SMOTE + GridSearchCV）")
    print("=" * 70)

    df = load_data()

    print("\n\n>>> EDA...")
    eda(df)

    print("\n\n>>> 特征工程...")
    X, y, feature_cols = feature_engineering(df)

    print("\n\n>>> SMOTE + GridSearchCV 训练...")
    results, models = train_with_smote_and_tuning(X, y, feature_cols)

    best = results.iloc[0]
    print(f"\n\n✅ 最佳模型: {best['Model']}")
    print(f"   F1: {best['F1 Score']:.4f}, AUC: {best['Test AUC']:.4f}")
    print(f"   召回率: {best['Recall']:.4f} (能识别{best['Recall']:.0%}的流失客户)")


if __name__ == '__main__':
    main()