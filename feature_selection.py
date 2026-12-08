import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.feature_selection import mutual_info_classif
import joblib
import warnings
warnings.filterwarnings('ignore')

from save_service import save_csv, save_pkl, save_plot, save_report, list_saved_files

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

print("RFM отбор признаков")

X = pd.read_csv("X_train_sample.csv")
y = pd.read_csv("y_train_sample.csv")

mask = ~y['recip_party'].isna()
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
feature_names = X.columns.tolist()

print(f"данные: {X_train.shape}")

# считаем важность
mi_scores = mutual_info_classif(X_train, y_train.values.ravel(), random_state=42)
rfm_results = pd.DataFrame({'feature': feature_names, 'importance': mi_scores}).sort_values('importance', ascending=False)
print("топ-10 признаков:")
print(rfm_results.head(10))

save_csv(rfm_results, "rfm_feature_importance.csv")

plt.figure(figsize=(12, 8))
sns.barplot(data=rfm_results.head(15), x='importance', y='feature', palette='viridis')
plt.title('Топ-15 признаков RFM')
plt.xlabel('Взаимная информация')
plt.ylabel('Признак')
plt.tight_layout()
save_plot("rfm_importance_plot.png")
plt.close()

TOP_N = 10
rfm_selected = rfm_results.head(TOP_N)['feature'].tolist()

# обучение моделей
def evaluate(model, X_tr, y_tr, X_te, y_te, name):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    m = {
        'accuracy': accuracy_score(y_te, y_pred),
        'f1_macro': f1_score(y_te, y_pred, average='macro'),
        'f1_weighted': f1_score(y_te, y_pred, average='weighted')
    }
    print(f"{name}: acc={m['accuracy']:.4f}, f1_macro={m['f1_macro']:.4f}, f1_w={m['f1_weighted']:.4f}")
    return m

results = {}

rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results["RF (все признаки)"] = evaluate(rf_base, X_train, y_train.values.ravel(), X_test, y_test.values.ravel(), "RF все")

rf_rfm = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results[f"RF (RFM, {len(rfm_selected)})"] = evaluate(rf_rfm, X_train[rfm_selected], y_train.values.ravel(), X_test[rfm_selected], y_test.values.ravel(), "RF RFM")

joblib.dump(rf_rfm, f"{MODELS_DIR}/rf_rfm_model.pkl")
print(f"модель сохранена: {MODELS_DIR}/rf_rfm_model.pkl")

results_df = pd.DataFrame([{'model': k, **v} for k, v in results.items()])
save_csv(results_df, "rfm_model_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.barplot(data=results_df, x='model', y='accuracy', ax=axes[0], palette='Blues')
axes[0].set_title('Accuracy'); axes[0].tick_params(axis='x', rotation=45); axes[0].set_ylim(0, 1)
sns.barplot(data=results_df, x='model', y='f1_macro', ax=axes[1], palette='Greens')
axes[1].set_title('F1-macro'); axes[1].tick_params(axis='x', rotation=45); axes[1].set_ylim(0, 1)
sns.barplot(data=results_df, x='model', y='f1_weighted', ax=axes[2], palette='Oranges')
axes[2].set_title('F1-weighted'); axes[2].tick_params(axis='x', rotation=45); axes[2].set_ylim(0, 1)
plt.tight_layout()
save_plot("rfm_comparison.png")
plt.close()

save_pkl(rfm_selected, "rfm_selected_features.pkl")
save_report("RFM", results, rfm_selected)

print("готово")
