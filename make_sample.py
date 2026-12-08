import pandas as pd
import pyarrow.parquet as pq

FILE = "contributions_v1001.parquet"
OUTPUT_FILE = "contributions_sample.parquet"
TARGET_ROWS = 300_000  # Целевой размер выборки (оптимально для DFS и GP на MacBook)

print(f"Открываем файл {FILE}...")
parquet_file = pq.ParquetFile(FILE)
total_rows = parquet_file.metadata.num_rows

# Вычисляем, какую долю строк нужно брать из каждого чанка
sample_frac = TARGET_ROWS / total_rows
print(f"Будем случайно выбирать {sample_frac:.4%} строк из каждого фрагмента.")

chunk_size = 200_000  # Читаем по 200 тысяч строк (занимает ~50 МБ памяти, абсолютно безопасно)
collected_chunks = []
processed_rows = 0

print("Начинаем поchunkовую обработку...")
for batch in parquet_file.iter_batches(batch_size=chunk_size):
    # Преобразуем в pandas только текущий маленький кусочек
    df_chunk = batch.to_pandas()
    
    # Делаем случайную выборку из этого кусочка
    df_sampled = df_chunk.sample(frac=sample_frac, random_state=42)
    collected_chunks.append(df_sampled)
    
    processed_rows += len(df_chunk)
    if processed_rows % 1_000_000 == 0:
        print(f"Обработано {processed_rows:,} из {total_rows:,} строк...")

print("Объединяем фрагменты в один DataFrame...")
df_final = pd.concat(collected_chunks, ignore_index=True)

# Корректируем до точного числа строк, если набрали чуть больше или меньше
if len(df_final) > TARGET_ROWS:
    df_final = df_final.sample(n=TARGET_ROWS, random_state=42)

print(f"Готово! Итоговый размер выборки: {len(df_final):,} строк.")
print("Сохраняем в новый легкий файл...")

# Сохраняем в новый parquet файл
df_final.to_parquet(OUTPUT_FILE, index=False)
print(f" Успешно сохранено в {OUTPUT_FILE}")