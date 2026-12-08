import pandas as pd
import pyarrow.parquet as pq

FILE = "contributions_v1001.parquet"

pf = pq.ParquetFile(FILE)
print("=" * 70)
print(f"Строк:    {pf.metadata.num_rows:,}")
print(f"Столбцов: {pf.metadata.num_columns}")
print("=" * 70)

df = pd.read_parquet(FILE)

print("\n СТОЛБЦЫ И ТИПЫ ")
print(df.dtypes)

print("\nПРОПУСКИ ")
missing = pd.DataFrame({
    "пропусков": df.isna().sum(),
    "доля, %": (df.isna().mean() * 100).round(2),
})
missing = missing.sort_values("пропусков", ascending=False)
print(missing)

total_missing = df.isna().sum().sum()
print(f"\nВсего пропусков: {total_missing:,} "
      f"({total_missing / df.size * 100:.2f}% от всех ячеек)")


print("\n ОБЩАЯ ИНФОРМАЦИЯ ")
df.info(memory_usage="deep")

print("\nЧИСЛОВАЯ СТАТИСТИКА")
print(df.describe(include="all").T)


print("\nчисло уникальных значений)")
nunique = df.nunique().sort_values(ascending=False)
print(nunique)

print(df.head())