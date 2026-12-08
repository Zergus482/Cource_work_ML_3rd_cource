import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

OUTPUT_DIR = "output"
VIZ_DIR = "visualization"

def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(VIZ_DIR, exist_ok=True)

def save_csv(df, filename):
    ensure_dirs()
    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False)
    print(f"сохранено: {path}")
    return path

def save_pkl(obj, filename):
    ensure_dirs()
    path = os.path.join(OUTPUT_DIR, filename)
    joblib.dump(obj, path)
    print(f"сохранено: {path}")
    return path

def save_plot(filename, dpi=150):
    ensure_dirs()
    path = os.path.join(VIZ_DIR, filename)
    plt.savefig(path, dpi=dpi, bbox_inches='tight')
    print(f"график сохранен: {path}")
    return path

def save_text(text, filename):
    ensure_dirs()
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"сохранено: {path}")
    return path

def save_report(method_name, results_dict, selected_features):
    ensure_dirs()
    report = f"ОТЧЕТ: {method_name}\n\n"
    report += f"Отобрано признаков: {len(selected_features)}\n"
    for f in selected_features:
        report += f"  - {f}\n"
    report += "\nРезультаты:\n"
    for model_name, metrics in results_dict.items():
        report += f"\n{model_name}:\n"
        for k, v in metrics.items():
            if isinstance(v, float):
                report += f"  {k}: {v:.4f}\n"
    filename = f"report_{method_name.lower()}.txt"
    return save_text(report, filename)

def list_saved_files():
    print("\nфайлы в output/:")
    if os.path.exists(OUTPUT_DIR):
        for f in sorted(os.listdir(OUTPUT_DIR)):
            print(f"  {f}")
    print("\nфайлы в visualization/:")
    if os.path.exists(VIZ_DIR):
        for f in sorted(os.listdir(VIZ_DIR)):
            print(f"  {f}")