import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import time
import os
import warnings
warnings.filterwarnings('ignore')

from save_service import save_csv, save_pkl, save_plot, save_report, list_saved_files

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

class DFSBranchAndBound:
    def __init__(self, estimator, scoring='accuracy', cv=3, min_features=1, max_features=None):
        self.estimator = estimator
        self.scoring = scoring
        self.cv = cv
        self.min_features = min_features
        self.max_features = max_features
        self.best_subset_ = None
        self.best_score_ = -np.inf
        self.subsets_evaluated_ = 0
        self.subsets_pruned_ = 0
        self.elapsed_time_ = 0

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        n = X.shape[1]
        if self.max_features is None:
            self.max_features = n
        print(f"запуск DFS, признаков: {n}, диапазон: [{self.min_features}, {self.max_features}]")
        t = time.time()
        self._dfs(X, y, [], list(range(n)))
        self.elapsed_time_ = time.time() - t
        print(f"готово за {self.elapsed_time_:.2f} сек")
        print(f"оценено: {self.subsets_evaluated_}, отсечено: {self.subsets_pruned_}")
        print(f"лучший score: {self.best_score_:.4f}")
        return self

    def _eval(self, X, y, subset):
        if len(subset) == 0:
            return -np.inf
        scores = cross_val_score(self.estimator, X[:, subset], y, cv=self.cv, scoring=self.scoring, n_jobs=-1)
        self.subsets_evaluated_ += 1
        return np.mean(scores)

    def _bound(self, X, y, subset, remaining):
        if len(subset) == 0:
            cur = 0.0
        else:
            cur = self._eval(X, y, subset)
        return cur + 0.10 * (1 - cur)

    def _dfs(self, X, y, cur, rem):
        if len(rem) == 0:
            return
        if len(cur) >= self.min_features:
            s = self._eval(X, y, cur)
            if s > self.best_score_:
                self.best_score_ = s
                self.best_subset_ = cur.copy()
                print(f"  новое лучшее: {s:.4f}, признаков: {len(cur)}")
        if len(cur) >= self.max_features:
            return
        if self._bound(X, y, cur, rem) <= self.best_score_:
            self.subsets_pruned_ += 1
            return
        for i, f in enumerate(rem):
            self._dfs(X, y, cur + [f], rem[i+1:])

    def transform(self, X):
        return np.array(X)[:, self.best_subset_]

    def get_support(self, feature_names=None):
        if feature_names is None:
            return self.best_subset_
        return [feature_names[i] for i in self.best_subset_]


print("DFS отбор признаков")

X = pd.read_csv("X_train_sample.csv")
y = pd.read_csv("y_train_sample.csv")
mask = ~y['recip_party'].isna()
X = X[mask].reset_index(drop=True)
y = y[mask].reset_index(drop=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
feature_names = X.columns.tolist()

est = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
dfs = DFSBranchAndBound(estimator=est, scoring='accuracy', cv=3, min_features=5, max_features=10)
dfs.fit(X_train.values, y_train.values.ravel())

dfs_selected = dfs.get_support(feature_names)
print(f"отобрано: {len(dfs_selected)} признаков")

info = pd.DataFrame([{
    'subsets_evaluated': dfs.subsets_evaluated_,
    'subsets_pruned': dfs.subsets_pruned_,
    'best_score': dfs.best_score_,
    'elapsed_time_sec': dfs.elapsed_time_,
    'n_features_selected': len(dfs_selected)
}])
save_csv(info, "dfs_search_info.csv")
save_csv(pd.DataFrame({'feature': dfs_selected, 'method': 'DFS'}), "dfs_selected_features.csv")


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
    return m


results = {}
rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results["RF (все)"] = evaluate(rf_base, X_train, y_train.values.ravel(), X_test, y_test.values.ravel(), "RF все")

rf_dfs = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
results[f"RF (DFS, {len(dfs_selected)})"] = evaluate(rf_dfs, X_train[dfs_selected], y_train.values.ravel(), X_test[dfs_selected], y_test.values.ravel(), "RF DFS")

joblib.dump(rf_dfs, f"{MODELS_DIR}/rf_dfs_model.pkl")
print(f"модель сохранена: {MODELS_DIR}/rf_dfs_model.pkl")

results_df = pd.DataFrame([{'model': k, 'accuracy': v['accuracy'], 'f1_macro': v['f1_macro'], 'f1_weighted': v['f1_weighted']} for k, v in results.items()])
save_csv(results_df, "dfs_model_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.barplot(data=results_df, x='model', y='accuracy', ax=axes[0], palette='Blues')
axes[0].set_title('Accuracy'); axes[0].tick_params(axis='x', rotation=45); axes[0].set_ylim(0, 1)
sns.barplot(data=results_df, x='model', y='f1_macro', ax=axes[1], palette='Greens')
axes[1].set_title('F1-macro'); axes[1].tick_params(axis='x', rotation=45); axes[1].set_ylim(0, 1)
sns.barplot(data=results_df, x='model', y='f1_weighted', ax=axes[2], palette='Oranges')
axes[2].set_title('F1-weighted'); axes[2].tick_params(axis='x', rotation=45); axes[2].set_ylim(0, 1)
plt.tight_layout()
save_plot("dfs_comparison.png")
plt.close()

save_pkl(dfs_selected, "dfs_selected_features.pkl")
save_pkl(dfs, "dfs_selector.pkl")
save_report("DFS", results, dfs_selected)

print("готово")