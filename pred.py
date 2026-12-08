import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
import joblib


# 1. ЗАГРУЗКА ДАННЫХ ИЗ ВЫБОРКИ

FILE = "contributions_sample.parquet"
print(f"Загрузка файла {FILE}...")

df = pd.read_parquet(FILE)
print(f"Исходный размер: {df.shape[0]:,} строк, {df.shape[1]} колонок")



# 2. РАБОТА С ЦЕЛЕВОЙ ПЕРЕМЕННОЙ


TARGET = 'recip_party'

# КРИТИЧНО: Удаляем строки с пропуском в целевой переменной
initial_rows = df.shape[0]
df = df.dropna(subset=[TARGET])
print(f"Удалено строк с пропуском в целевой переменной: {initial_rows - df.shape[0]:,}")
print(f"Осталось строк для работы: {df.shape[0]:,}")

# Очистка целевой переменной от пробелов и приведение к нижнему регистру
df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()

# Дополнительная проверка: удаляем строки с некорректными значениями
df = df[df[TARGET].isin(['d', 'r', 'i', '3', 'l', 'u'])]
print(f"После фильтрации классов: {df.shape[0]:,} строк")



# 3. УДАЛЕНИЕ БЕСПОЛЕЗНЫХ КОЛОНОК

# Удаляем:
# 1. Колонки с критическим количеством пропусков (>90%)
# 2. Колонки с ID (org_id, recip_id) - они не несут полезной информации

cols_to_drop = [
    'org_llm_consensus',      # 95% пропусков
    'org_llm_rounds',         # 95% пропусков
    'org_id',                 # уникальный ID организации
    'recip_id',               # уникальный ID получателя
                
]

df = df.drop(columns=cols_to_drop, errors='ignore')
print(f"Удалены колонки: {cols_to_drop}")
print(f"Осталось признаков: {df.shape[1] - 1} (без целевой переменной)")


# 4. ЗАПОЛНЕНИЕ ПРОПУСКОВ

# Разделяем колонки на числовые и категориальные
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'string']).columns.tolist()

# Убираем целевую переменную из списка признаков
if TARGET in categorical_cols:
    categorical_cols.remove(TARGET)

print("Заполнение пропусков в категориальных признаках значением 'Unknown'...")
# Заполняем пропуски в строках специальным значением
df[categorical_cols] = df[categorical_cols].fillna('Unknown')
df[categorical_cols] = df[categorical_cols].astype(str)

print("Заполнение пропусков в числовых признаках медианой...")
# Для числовых признаков используем медиану
for col in numeric_cols:
    median_val = df[col].median()
    df[col] = df[col].fillna(median_val if not pd.isna(median_val) else 0)


# 5. ОПТИМИЗАЦИЯ ПАМЯТИ

print("Оптимизация типов данных для экономии памяти...")
for col in categorical_cols:
    df[col] = df[col].astype('category')

for col in numeric_cols:
    if str(df[col].dtype).startswith('float'):
        df[col] = pd.to_numeric(df[col], downcast='float')
    elif str(df[col].dtype).startswith('int'):
        df[col] = pd.to_numeric(df[col], downcast='integer')

print(f"Размер датафрейма после оптимизации: {df.memory_usage(deep=True).sum() / (1024**3):.2f} ГБ")


# 6. КОДИРОВАНИЕ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ
print("Кодирование категориальных признаков...")
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
df_encoded = df.copy()

# Преобразуем категориальные колонки обратно в object для кодирования
for col in categorical_cols:
    df_encoded[col] = df_encoded[col].astype(str)

df_encoded[categorical_cols] = encoder.fit_transform(df_encoded[categorical_cols])


# 7. ФИНАЛЬНАЯ СТРАТИФИЦИРОВАННАЯ ВЫБОРКА (200К СТРОК)

SAMPLE_SIZE = 200_000

print(f"Выполнение стратифицированной выборки ({SAMPLE_SIZE:,} строк)...")

# Убедимся, что у нас достаточно строк
if len(df_encoded) < SAMPLE_SIZE:
    print(f"ВНИМАНИЕ: В данных только {len(df_encoded):,} строк, используем все")
    df_sampled = df_encoded.copy()
else:
    df_sampled, _ = train_test_split(
        df_encoded, 
        train_size=SAMPLE_SIZE, 
        stratify=df_encoded[TARGET],
        random_state=42
    )

# Разделение на признаки (X) и целевую переменную (y)
X = df_sampled.drop(columns=[TARGET])
y = df_sampled[[TARGET]]

#  Финальная проверка на NaN
print("\nФинальная проверка на пропуски...")
print(f"Пропусков в X: {X.isna().sum().sum()}")
print(f"Пропусков в y: {y.isna().sum().sum()}")

if X.isna().sum().sum() > 0:
    print("ВНИМАНИЕ: В X есть пропуски, заполняем нулями...")
    X = X.fillna(0)

if y.isna().sum().sum() > 0:
    print("ВНИМАНИЕ: В y есть пропуски, удаляем такие строки...")
    mask = ~y[TARGET].isna()
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)

print(f"\nИтоговая форма X: {X.shape}, y: {y.shape}")
print("Распределение целевого признака в выборке:")
print(y[TARGET].value_counts(normalize=True))


# 8. СОХРАНЕНИЕ ПОДГОТОВЛЕННЫХ ДАННЫХ

print("\nСохранение подготовленных данных...")
X.to_csv("X_train_sample.csv", index=False)
y.to_csv("y_train_sample.csv", index=False)

# Сохраняем encoder и список колонок
joblib.dump(encoder, "ordinal_encoder.pkl")
joblib.dump(categorical_cols, "categorical_cols.pkl")
joblib.dump(numeric_cols, "numeric_cols.pkl")


print("ПРЕДОБРАБОТКА ЗАВЕРШЕНА УСПЕШНО!")


print(f"\nИспользованные признаки ({X.shape[1]} шт.):")
for i, col in enumerate(X.columns, 1):
    print(f"  {i}. {col}")