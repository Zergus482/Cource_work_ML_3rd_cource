import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
from gplearn.genetic import SymbolicTransformer
import joblib
import time
import os
import warnings
warnings.filterwarnings('ignore')

from save_service import save_csv, save_pkl, save_plot, save_report, list_saved_files

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# создаем папку models если её нет
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def fmt_time(s):
    if s < 60:
        return f"{s:.2f} сек"
    m = int(s // 60)
    sec = s % 60
    return f"{m} мин {sec:.2f} сек"


t_all = time.time()
timing = {}

print("GP отбор признаков")

# загрузка данных
t0 = time.time()
X = pd.read_csv("X_train_sample.csv")
y = pd.read_csv("y_train_sample.csv")

mask = ~y['recip_party'].isna()
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

le = LabelEncoder()
y_train_str = y_train.values.ravel()
y_test_str = y_test.values.ravel()
y_train_enc = le.fit_transform(y_train_str)
y_test_enc = le.transform(y_test_str)
print(f"классы: {list(le.classes_)}")
timing['загрузка'] = time.time() - t0

# запуск символьной регрессии
print("запуск GP...")
st = SymbolicTransformer(
    generations=10,
    population_size=500,
    hall_of_fame=50,
    n_components=10,
    function_set=['add', 'sub', 'mul', 'div', 'sqrt', 'log', 'abs', 'neg', 'inv'],
    parsimony_coefficient=0.01,
    max_samples=0.9,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

t0 = time.time()
X_train_gp = st.fit_transform(X_train, y_train_enc)
timing['GP fit'] = time.time() - t0
print(f"GP fit: {fmt_time(timing['GP fit'])}")

t0 = time.time()
X_test_gp = st.transform(X_test)
timing['GP transform'] = time.time() - t0

print(f"создано признаков: {X_train_gp.shape[1]}")

# сохраняем информацию о лучших программах GP
progs = []
for i, p in enumerate(st._best_programs):
    progs.append({
        'idx': i,
        'fitness': p.fitness_,
        'raw_fitness': p.raw_fitness_,
        'depth': p.depth_,
        'length': p.length_,
        'formula': str(p)
    })
save_csv(pd.DataFrame(progs), "gp_programs_info.csv")

# график fitness программ
plt.figure(figsize=(12, 6))
plt.bar(range(len(progs)), [p['fitness'] for p in progs], color='purple', alpha=0.7)
plt.title('Fitness программ GP')
plt.xlabel('Индекс')
plt.ylabel('Fitness')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
save_plot("gp_fitness_plot.png")
plt.close()

gp_features = [f'gp_feature_{i}' for i in range(X_train_gp.shape[1])]


# функция для обучения модели и замера метрик
def evaluate(model, X_tr, y_tr, X_te, y_te, name):
    t0 = time.time()
    model.fit(X_tr, y_tr)
    tt = time.time() - t0
    t0 = time.time()
    y_pred = model.predict(X_te)
    tp = time.time() - t0
    m = {
        'accuracy': accuracy_score(y_te, y_pred),
        'f1_macro': f1_score(y_te, y_pred, average='macro'),
        'f1_weighted': f1_score(y_te, y_pred, average='weighted'),
        'train_time': tt,
        'pred_time': tp
    }
    print(f"{name}: acc={m['accuracy']:.4f}, f1={m['f1_macro']:.4f}, train={tt:.2f}s, pred={tp:.2f}s")
    return m, model


results = {}

# обучаем и сохраняем модель на всех признаках
print("\nобучение RF на всех признаках...")
rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
metrics_base, model_base = evaluate(rf_base, X_train, y_train_str, X_test, y_test_str, "RF все")
results["RF (все)"] = metrics_base

# сохраняем модель в папку models/
joblib.dump(model_base, f"{MODELS_DIR}/rf_all_model.pkl")
print(f"модель сохранена: {MODELS_DIR}/rf_all_model.pkl")

# обучаем и сохраняем модель на GP-признаках
print(f"\nобучение RF на {X_train_gp.shape[1]} GP-признаках...")
rf_gp = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
metrics_gp, model_gp = evaluate(rf_gp, X_train_gp, y_train_str, X_test_gp, y_test_str, "RF GP")
results[f"RF (GP, {X_train_gp.shape[1]})"] = metrics_gp

# сохраняем модель в папку models/
joblib.dump(model_gp, f"{MODELS_DIR}/rf_gp_model.pkl")
print(f"модель сохранена: {MODELS_DIR}/rf_gp_model.pkl")

# сохраняем таблицу сравнения
results_df = pd.DataFrame([
    {'model': k, 'accuracy': v['accuracy'], 'f1_macro': v['f1_macro'], 'f1_weighted': v['f1_weighted']}
    for k, v in results.items()
])
save_csv(results_df, "gp_model_comparison.csv")

# рисуем графики сравнения
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.barplot(data=results_df, x='model', y='accuracy', ax=axes[0], palette='Blues')
axes[0].set_title('Accuracy'); axes[0].tick_params(axis='x', rotation=45); axes[0].set_ylim(0, 1)
sns.barplot(data=results_df, x='model', y='f1_macro', ax=axes[1], palette='Greens')
axes[1].set_title('F1-macro'); axes[1].tick_params(axis='x', rotation=45); axes[1].set_ylim(0, 1)
sns.barplot(data=results_df, x='model', y='f1_weighted', ax=axes[2], palette='Oranges')
axes[2].set_title('F1-weighted'); axes[2].tick_params(axis='x', rotation=45); axes[2].set_ylim(0, 1)
plt.tight_layout()
save_plot("gp_comparison.png")
plt.close()

# сохраняем артефакты в output/
save_pkl(st, "gp_transformer.pkl")
save_pkl(gp_features, "gp_selected_features.pkl")
save_pkl(le, "gp_label_encoder.pkl")
save_report("GP", results, gp_features)

# итоговая статистика времени
timing['всего'] = time.time() - t_all
timing_df = pd.DataFrame([{'этап': k, 'время_сек': v, 'время': fmt_time(v)} for k, v in timing.items()])
save_csv(timing_df, "gp_timing_stats.csv")

print(f"\nвремя по этапам:")
for _, r in timing_df.iterrows():
    print(f"  {r['этап']}: {r['время']}")
print(f"\nготово за {fmt_time(timing['всего'])}")

print(f"\nсохраненные модели в {MODELS_DIR}/:")
print(f"  - rf_all_model.pkl (RandomForest на всех признаках)")
print(f"  - rf_gp_model.pkl (RandomForest на GP-признаках)")
