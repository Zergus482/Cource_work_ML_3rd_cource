import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # чтобы matplotlib не пытался открывать окна
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import joblib
import time
import warnings
warnings.filterwarnings('ignore')

from save_service import save_csv, save_plot, list_saved_files

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("финальное сравнение")
print("=" * 70)

# загружаем данные
X = pd.read_csv("X_train_sample.csv")
y = pd.read_csv("y_train_sample.csv")

# убираем строки где нет целевой переменной (на всякий случай)
mask = ~y['recip_party'].isna()
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)

# делим на train/test, stratify=y чтобы пропорции классов сохранились
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
y_train_arr = y_train.values.ravel()
y_test_arr = y_test.values.ravel()

print(f"train: {X_train.shape}, test: {X_test.shape}")

# загружаем отобранные признаки из прошлых скриптов
print("загрузка результатов отбора...")
rfm_features = joblib.load("output/rfm_selected_features.pkl")
dfs_features = joblib.load("output/dfs_selected_features.pkl")

# для GP нужно не просто взять колонки, а применить трансформер к данным
# трансформер создает новые признаки из старых по формулам, которые нашел GP
gp_transformer = joblib.load("output/gp_transformer.pkl")
X_train_gp = gp_transformer.transform(X_train)
X_test_gp = gp_transformer.transform(X_test)

print(f"rfm: {len(rfm_features)} признаков")
print(f"dfs: {len(dfs_features)} признаков")
print(f"gp: {X_train_gp.shape[1]} признаков")


# функция для обучения модели и замера метрик
def evaluate(model, X_tr, y_tr, X_te, y_te, name):
    # замеряем время обучения
    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0
    
    # замеряем время предсказания
    t0 = time.time()
    y_pred = model.predict(X_te)
    pred_time = time.time() - t0
    
    # считаем метрики
    acc = accuracy_score(y_te, y_pred)
    f1_m = f1_score(y_te, y_pred, average='macro')  # macro - усреднение по всем классам
    f1_w = f1_score(y_te, y_pred, average='weighted')  # weighted - с учетом размера классов
    
    print(f"{name:<40} | acc: {acc:.4f} | f1_macro: {f1_m:.4f} | train: {train_time:.2f}s")
    
    return {
        'model': name.split(' (')[0],
        'features': name.split(' (')[1].replace(')', ''),
        'accuracy': acc,
        'f1_macro': f1_m,
        'f1_weighted': f1_w,
        'train_time': train_time,
        'pred_time': pred_time
    }


print("\nзапуск экспериментов...")
print("-" * 70)

results = []

# ============ RANDOM FOREST ============
# RF не требует масштабирования, он сам по себе работает с любыми числами

# на всех признаках (базовая линия)
rf1 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results.append(evaluate(rf1, X_train, y_train_arr, X_test, y_test_arr, "RandomForest (все признаки)"))

# на признаках от RFM
rf2 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results.append(evaluate(rf2, X_train[rfm_features], y_train_arr, X_test[rfm_features], y_test_arr, "RandomForest (RFM)"))

# на признаках от DFS
rf3 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results.append(evaluate(rf3, X_train[dfs_features], y_train_arr, X_test[dfs_features], y_test_arr, "RandomForest (DFS)"))

# на признаках от GP
rf4 = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results.append(evaluate(rf4, X_train_gp, y_train_arr, X_test_gp, y_test_arr, "RandomForest (GP)"))


# ============ LOGISTIC REGRESSION ============

# масштабируем все признаки
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit - считает среднее и станд отклонение
X_test_scaled = scaler.transform(X_test)        # transform - применяет эти же значения к тесту

# на всех признаках
lr1 = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
results.append(evaluate(lr1, X_train_scaled, y_train_arr, X_test_scaled, y_test_arr, "LogReg (все признаки)"))

# на признаках от RFM
# тут нужно взять из масштабированных данных только нужные колонки
# get_indexer возвращает номера колонок по их названиям
idx_rfm = X.columns.get_indexer(rfm_features)
lr2 = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
results.append(evaluate(lr2, X_train_scaled[:, idx_rfm], y_train_arr, X_test_scaled[:, idx_rfm], y_test_arr, "LogReg (RFM)"))

# на признаках от DFS
idx_dfs = X.columns.get_indexer(dfs_features)
lr3 = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
results.append(evaluate(lr3, X_train_scaled[:, idx_dfs], y_train_arr, X_test_scaled[:, idx_dfs], y_test_arr, "LogReg (DFS)"))

# на признаках от GP
# для GP нужен отдельный скейлер, потому что это совсем другие признаки (не из X_train)
scaler_gp = StandardScaler()
X_train_gp_scaled = scaler_gp.fit_transform(X_train_gp)
X_test_gp_scaled = scaler_gp.transform(X_test_gp)

lr4 = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
results.append(evaluate(lr4, X_train_gp_scaled, y_train_arr, X_test_gp_scaled, y_test_arr, "LogReg (GP)"))

print("-" * 70)

# сохраняем таблицу результатов
results_df = pd.DataFrame(results)
save_csv(results_df, "final_comparison.csv")

# рисуем графики
print("\nрисуем графики...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# accuracy по методам отбора
sns.barplot(data=results_df, x='features', y='accuracy', hue='model', ax=axes[0], palette='Set2')
axes[0].set_title('Accuracy')
axes[0].tick_params(axis='x', rotation=15)
axes[0].set_ylim(0, 1)
axes[0].legend(title='модель')

# f1_macro по методам отбора
sns.barplot(data=results_df, x='features', y='f1_macro', hue='model', ax=axes[1], palette='Set2')
axes[1].set_title('F1-macro')
axes[1].tick_params(axis='x', rotation=15)
axes[1].set_ylim(0, 1)
axes[1].legend(title='модель')

plt.tight_layout()
save_plot("final_comparison_barplot.png")
plt.close()

print("\nготово")
