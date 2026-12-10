import time
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Тут лежит уже подготовленная выборка, чтобы не гонять полный датасет каждый раз
X = pd.read_csv("X_train_sample.csv")
y = pd.read_csv("y_train_sample.csv")["recip_party"]

sizes = [10_000, 50_000, 100_000]
rfm = joblib.load("output/rfm_selected_features.pkl")
dfs = joblib.load("output/dfs_selected_features.pkl")
gp = joblib.load("output/gp_transformer.pkl")

# Сначала делаем одно общее разбиение. Тестовые строки дальше не меняются.
x_pool, x_test, y_pool, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

results = []

for size in sizes:
    if size > len(x_pool):
        print(f"Пропускаю {size}: в обучающей части только {len(x_pool)} строк")
        continue

    # Берем одинаковые по составу классов подвыборки из общего train.
    x_train, _, y_train, _ = train_test_split(
        x_pool, y_pool, train_size=size, random_state=42, stratify=y_pool
    )

    gp_train = gp.transform(x_train)
    gp_test = gp.transform(x_test)
    variants = {
        "все признаки": (x_train, x_test),
        "RFM": (x_train[rfm], x_test[rfm]),
        "DFS": (x_train[dfs], x_test[dfs]),
        "GP": (gp_train, gp_test),
    }

    for name, (train_data, test_data) in variants.items():
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        start = time.time()
        model.fit(train_data, y_train)
        train_seconds = time.time() - start

        start = time.time()
        pred = model.predict(test_data)
        predict_seconds = time.time() - start

        results.append({
            "строк": size,
            "вариант признаков": name,
            "число признаков": train_data.shape[1],
            "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"),
            "время обучения, сек": round(train_seconds, 2),
            "время предсказания, сек": round(predict_seconds, 2),
        })
        print(f"{size:>6} строк | {name:<15} | fit {train_seconds:.1f} сек")

pd.DataFrame(results).to_csv("output/benchmark_results.csv", index=False)
print("Результаты записаны в output/benchmark_results.csv")
