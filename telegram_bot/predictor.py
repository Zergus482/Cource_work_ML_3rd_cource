"""Загрузка обученных моделей и подготовка входных данных для Telegram-бота."""
from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "output"

MODELS = {
    "all": ("RandomForest (все признаки)", "rf_all_model.pkl"),
    "rfm": ("RandomForest (RFM)", "rf_rfm_model.pkl"),
    "dfs": ("RandomForest (DFS)", "rf_dfs_model.pkl"),
    "gp": ("RandomForest (GP)", "rf_gp_model.pkl"),
}
PARTY_NAMES = {
    "r": "Republican Party",
    "d": "Democratic Party",
    "i": "Independent",
    "l": "Libertarian Party",
    "u": "Unknown / unclassified",
    "3": "Other / third-party candidate",
}


def load_artifact(path: Path):
    """Загрузить pickle/joblib-артефакт с поддержкой обоих форматов."""
    try:
        return joblib.load(path)
    except Exception:
        with path.open("rb") as file:
            return pickle.load(file)


class DonationPredictor:
    """Общий прогнозный путь для моделей, сохранённых в папках проекта."""

    def __init__(self):
        try:
            self.sample = pd.read_csv(PROJECT_DIR / "X_train_sample.csv")
        except Exception as exc:
            raise RuntimeError(f"Не удалось загрузить X_train_sample.csv: {exc}") from exc
        if self.sample.empty:
            raise RuntimeError("X_train_sample.csv не содержит строк")

        self.encoder = self._load_required("ordinal_encoder.pkl", OUTPUT_DIR, PROJECT_DIR)
        self.categorical_columns = list(getattr(self.encoder, "feature_names_in_", []))
        missing_columns = [c for c in self.categorical_columns if c not in self.sample.columns]
        if missing_columns:
            raise RuntimeError("В X_train_sample.csv отсутствуют категории: " + ", ".join(missing_columns))

        self.label_encoder = self._load_optional("gp_label_encoder.pkl", OUTPUT_DIR)
        self.feature_sets = {
            "rfm": self._load_optional("rfm_selected_features.pkl", OUTPUT_DIR),
            "dfs": self._load_optional("dfs_selected_features.pkl", OUTPUT_DIR),
        }
        self.gp_transformer = self._load_optional("gp_transformer.pkl", OUTPUT_DIR)
        self.models = {}
        self.unavailable = {}
        for key, (title, filename) in MODELS.items():
            try:
                model = self._load_required(filename, MODEL_DIR)
                if key in ("rfm", "dfs") and self.feature_sets[key] is None:
                    raise FileNotFoundError(f"Не найден список признаков для {title}")
                if key == "gp" and self.gp_transformer is None:
                    raise FileNotFoundError("Не найден output/gp_transformer.pkl")
                self.models[key] = model
            except Exception as exc:
                self.unavailable[key] = str(exc)

        if not self.models:
            raise RuntimeError("Не удалось загрузить ни одной модели: " + "; ".join(self.unavailable.values()))

        self.examples = self._make_examples()

    @staticmethod
    def _load_required(filename, *directories):
        errors = []
        for directory in directories:
            path = directory / filename
            if not path.exists():
                continue
            try:
                return load_artifact(path)
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        if errors:
            raise RuntimeError("Не удалось загрузить файл: " + "; ".join(errors))
        raise FileNotFoundError(f"Файл {filename} не найден в: " + ", ".join(map(str, directories)))

    @staticmethod
    def _load_optional(filename, directory):
        path = directory / filename
        if not path.exists():
            return None
        try:
            return load_artifact(path)
        except Exception:
            return None

    def _make_examples(self):
        """Декодировать первую строку только для подсказок пользователю."""
        first = self.sample.iloc[0].astype(object).copy()
        if self.categorical_columns:
            try:
                decoded = self.encoder.inverse_transform(self.sample.loc[[0], self.categorical_columns])[0]
                for name, value in zip(self.categorical_columns, decoded):
                    first[name] = value
            except Exception:
                # Для подсказок можно использовать код исходного CSV, если старый
                # encoder не поддерживает inverse_transform текущего DataFrame.
                pass
        return {name: first[name] for name in self.sample.columns}

    @property
    def columns(self):
        return list(self.sample.columns)

    def example_for(self, name):
        return self.examples.get(name, "")

    def predict(self, model_key, values):
        if model_key not in self.models:
            reason = self.unavailable.get(model_key, "Модель недоступна")
            raise RuntimeError(reason)
        missing = [column for column in self.columns if column not in values]
        if missing:
            raise ValueError("Не заданы признаки: " + ", ".join(missing))

        row = {}
        categorical = set(self.categorical_columns)
        for name in self.columns:
            raw = values[name]
            if name in categorical:
                row[name] = str(raw).strip()
                if not row[name]:
                    raise ValueError(f"Не заполнен категориальный признак {name}")
            else:
                try:
                    value = float(str(raw).strip().replace(",", "."))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Признак {name} должен быть числом") from exc
                if not np.isfinite(value):
                    raise ValueError(f"Для признака {name} укажите конечное число")
                row[name] = value

        frame = pd.DataFrame([row], columns=self.columns)
        if self.categorical_columns:
            try:
                encoded = self.encoder.transform(frame[self.categorical_columns].astype(str))
            except Exception as exc:
                raise ValueError(f"Не удалось закодировать категории: {exc}") from exc
            # Столбцы заменяются целиком: pandas 3 запрещает присваивать float
            # массив строковым столбцам через .loc.
            for index, name in enumerate(self.categorical_columns):
                frame[name] = encoded[:, index]

        if model_key in self.feature_sets:
            frame = frame.loc[:, list(self.feature_sets[model_key])]
        elif model_key == "gp":
            feature_names = list(frame.columns)
            expected = getattr(self.gp_transformer, "n_features_in_", len(feature_names))
            if len(feature_names) != expected and "total_amount" in feature_names and len(feature_names) - 1 == expected:
                feature_names.remove("total_amount")
            if len(feature_names) != expected:
                raise ValueError(f"GP-преобразователь ожидает {expected} признаков, получено {len(feature_names)}")
            try:
                frame = self.gp_transformer.transform(frame[feature_names])
            except Exception as exc:
                raise RuntimeError(f"Не удалось преобразовать признаки для GP: {exc}") from exc

        prediction = self.models[model_key].predict(frame)[0]
        if self.label_encoder is not None:
            classes = getattr(self.label_encoder, "classes_", [])
            if not any(str(prediction) == str(label) for label in classes):
                try:
                    prediction = self.label_encoder.inverse_transform(np.asarray([int(prediction)], dtype=int))[0]
                except (TypeError, ValueError, IndexError):
                    pass
        code = str(prediction).strip()
        return code, PARTY_NAMES.get(code.lower(), f"Unrecognized party ({code})")
