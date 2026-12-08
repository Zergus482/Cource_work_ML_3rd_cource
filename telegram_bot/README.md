# Telegram-бот для прогноза партии

Бот использует обученные RandomForest-модели из `../models/` и артефакты из `../output/`. Пользователь выбирает модель, затем вводит значения признаков по одному. Категории отправляются текстом, числовые признаки проверяются как числа.

## Запуск

1. Создайте бота через BotFather и получите токен.
2. Откройте терминал в корневой папке проекта и установите зависимости:

   ```bash
   venv/bin/python -m pip install -r telegram_bot/requirements.txt
   ```

3. Скопируйте пример настроек в локальный `.env` и вставьте новый токен:

   ```bash
   cp telegram_bot/.env.example telegram_bot/.env
   ```

   Откройте `telegram_bot/.env` и укажите строку `BOT_TOKEN=ваш_токен`. Файл `.env` исключён из Git.

4. Запустите бота из корневой папки проекта:

   ```bash
   venv/bin/python telegram_bot/bot.py
   ```

В Telegram отправьте боту `/start`, выберите модель и вводите признаки по очереди. `/cancel` отменяет текущий ввод. Вместо файла `.env` можно задать переменную окружения `BOT_TOKEN`. Не добавляйте токен в исходный код или репозиторий.

## Файлы проекта, которые нужны боту

- `X_train_sample.csv`
- `ordinal_encoder.pkl` в корне проекта или `output/ordinal_encoder.pkl`
- `models/rf_all_model.pkl`, `models/rf_rfm_model.pkl`, `models/rf_dfs_model.pkl`, `models/rf_gp_model.pkl`
- `output/rfm_selected_features.pkl`, `output/dfs_selected_features.pkl`, `output/gp_transformer.pkl`
- `output/gp_label_encoder.pkl` для числового декодирования классов
