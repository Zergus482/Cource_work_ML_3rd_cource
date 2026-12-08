"""Telegram-бот для прогнозирования стороны политических пожертвований."""
import asyncio
import html
import logging
import math
import os
from pathlib import Path

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from predictor import DonationPredictor, MODELS


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
router = Router()
predictor = DonationPredictor()


def get_bot_token():
    """Взять BOT_TOKEN из окружения или из локального игнорируемого .env."""
    token = os.getenv("BOT_TOKEN", "").strip()
    if token:
        return token

    env_path = Path(__file__).with_name(".env")
    if env_path.exists():
        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", maxsplit=1)
                if name.strip() == "BOT_TOKEN":
                    return value.strip().strip("\"'").strip()
        except OSError as exc:
            raise RuntimeError(f"Не удалось прочитать {env_path.name}: {exc}") from exc
    return ""


class PredictionFlow(StatesGroup):
    choosing_model = State()
    entering_values = State()


def model_keyboard():
    buttons = []
    for key, (title, _) in MODELS.items():
        if key in predictor.models:
            buttons.append([InlineKeyboardButton(text=title, callback_data=f"model:{key}")])
    return InlineKeyboardMarkup(inline_keyboard=buttons)


def again_keyboard():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="Новый прогноз", callback_data="action:new")],
    ])


async def ask_next_feature(message: Message, state: FSMContext):
    data = await state.get_data()
    entered = data.get("values", {})
    if len(entered) >= len(predictor.columns):
        await run_prediction(message, state, data)
        return

    name = predictor.columns[len(entered)]
    example = predictor.example_for(name)
    safe_name = html.escape(str(name))
    if name in predictor.categorical_columns:
        hint = f"Пример: {html.escape(str(example))}" if example != "" else "Введите текстовое значение."
    else:
        hint = f"Пример числа: {html.escape(str(example))}"
    await message.answer(f"Введите значение признака <b>{safe_name}</b>.\n{hint}")


async def run_prediction(message: Message, state: FSMContext, data):
    model_key = data["model_key"]
    title = MODELS[model_key][0]
    try:
        code, party = await asyncio.to_thread(predictor.predict, model_key, data["values"])
        await message.answer(
            f"<b>Результат прогноза</b>\n"
            f"Модель: {html.escape(title)}\n"
            f"Партия: <b>{html.escape(party)}</b>\n"
            f"Код класса: {html.escape(code)}",
            reply_markup=again_keyboard(),
        )
    except Exception as exc:
        logging.exception("Ошибка прогнозирования моделью %s", title)
        await message.answer(f"Не удалось выполнить прогноз: {exc}", reply_markup=again_keyboard())
    await state.clear()


@router.message(CommandStart())
async def start(message: Message, state: FSMContext):
    await state.clear()
    await state.set_state(PredictionFlow.choosing_model)
    available = len(predictor.models)
    await message.answer(
        "Выберите обученную модель для прогноза партии.\n"
        f"Доступно моделей: {available} из {len(MODELS)}.",
        reply_markup=model_keyboard(),
    )


@router.message(Command("cancel"))
async def cancel(message: Message, state: FSMContext):
    await state.clear()
    await message.answer("Ввод отменён. Чтобы начать заново, отправьте /start.")


@router.callback_query(F.data == "action:new")
async def new_prediction(callback: CallbackQuery, state: FSMContext):
    await callback.answer()
    await state.clear()
    await state.set_state(PredictionFlow.choosing_model)
    await callback.message.answer("Выберите модель:", reply_markup=model_keyboard())


@router.callback_query(F.data.startswith("model:"))
async def choose_model(callback: CallbackQuery, state: FSMContext):
    await callback.answer()
    model_key = callback.data.split(":", maxsplit=1)[1]
    if model_key not in predictor.models:
        reason = predictor.unavailable.get(model_key, "Модель не загружена")
        await callback.message.answer(f"Эта модель недоступна: {reason}")
        return
    await state.set_data({"model_key": model_key, "values": {}})
    await state.set_state(PredictionFlow.entering_values)
    title = MODELS[model_key][0]
    await callback.message.answer(
        f"Выбрана модель <b>{title}</b>.\n"
        f"Пришлите значения {len(predictor.columns)} признаков по очереди.\n"
        "Для отмены отправьте /cancel."
    )
    await ask_next_feature(callback.message, state)


@router.message(PredictionFlow.entering_values)
async def receive_feature(message: Message, state: FSMContext):
    data = await state.get_data()
    entered = data.get("values", {})
    if len(entered) >= len(predictor.columns):
        await run_prediction(message, state, data)
        return

    name = predictor.columns[len(entered)]
    text = (message.text or "").strip()
    if not text:
        await message.answer("Значение не должно быть пустым. Попробуйте ещё раз.")
        return

    if name not in predictor.categorical_columns:
        try:
            number = float(text.replace(",", "."))
            if not math.isfinite(number):
                raise ValueError
        except ValueError:
            await message.answer(f"Для признака <b>{name}</b> нужно ввести число.")
            return
        entered[name] = number
    else:
        entered[name] = text

    await state.update_data(values=entered)
    if len(entered) == len(predictor.columns):
        await run_prediction(message, state, await state.get_data())
    else:
        await ask_next_feature(message, state)


async def main():
    token = get_bot_token()
    if not token:
        raise RuntimeError("Токен не задан. Создайте telegram_bot/.env с записью BOT_TOKEN=ваш_токен.")
    bot = Bot(token=token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    logging.info("Telegram-бот запущен; доступные модели: %s", ", ".join(predictor.models))
    await dispatcher.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
