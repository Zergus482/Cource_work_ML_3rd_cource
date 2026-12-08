"""Графическое приложение для классификации политических пожертвований."""
import sys
import pickle
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox,
    QStatusBar, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget, QHeaderView, QAbstractItemView, QPlainTextEdit, QFrame, QLineEdit,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"
LOG_FILE = BASE_DIR / "prediction_logs.jsonl"
MODEL_FILES = {
    "RandomForest (все признаки)": "rf_all_model.pkl",
    "RandomForest (RFM)": "rf_rfm_model.pkl",
    "RandomForest (DFS)": "rf_dfs_model.pkl",
    "RandomForest (GP)": "rf_gp_model.pkl",
}
SELECTED_FILES = {"RFM": "rfm_selected_features.pkl", "DFS": "dfs_selected_features.pkl"}
PARTY_NAMES = {
    "r": "Republican Party",
    "d": "Democratic Party",
    "i": "Independent",
    "l": "Libertarian Party",
    "u": "Unknown / unclassified",
    "3": "Other / third-party candidate",
}


def load_pickle(path):
    """Загрузить pickle/joblib с понятной ошибкой при проблемах файла."""
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as stream:
            return pickle.load(stream)


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, width=9, height=5):
        self.figure = Figure(figsize=(width, height), tight_layout=True)
        super().__init__(self.figure)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Классификация политических пожертвований")
        self.setMinimumSize(1200, 800)
        self.setStatusBar(QStatusBar(self))
        self.statusBar().showMessage("Загрузка данных и моделей…")
        self.models = {}
        self.artifacts = {}
        self.fields = {}
        self.sample = pd.DataFrame()
        self.y_sample = pd.DataFrame()
        self._load_training_data()
        self._build_menu()
        self.load_models(show_errors=False)
        self._build_ui()
        self._style()

    def _load_training_data(self):
        try:
            self.sample = pd.read_csv(BASE_DIR / "X_train_sample.csv")
            self.y_sample = pd.read_csv(BASE_DIR / "y_train_sample.csv")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка данных", f"Не удалось загрузить CSV-файлы:\n{exc}")

    def _build_menu(self):
        file_menu = self.menuBar().addMenu("Файл")
        load_action = file_menu.addAction("Загрузить модели")
        load_action.triggered.connect(lambda: self.load_models(show_errors=True))
        file_menu.addSeparator()
        exit_action = file_menu.addAction("Выход")
        exit_action.triggered.connect(self.close)

    def _build_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.tabs.addTab(self._prediction_tab(), "Прогноз")
        self.tabs.addTab(self._visualization_tab(), "Визуализации")
        self.tabs.addTab(self._logs_tab(), "Логи")

    def _logs_tab(self):
        """Показать журнал прогнозов; записи сохраняются между запусками."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.addWidget(QLabel(f"История прогнозов сохраняется в {LOG_FILE.name}"))
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Здесь появятся записи о запусках прогнозирования.")
        layout.addWidget(self.log_view)
        try:
            if LOG_FILE.exists():
                with LOG_FILE.open("r", encoding="utf-8") as log_file:
                    for line in log_file:
                        try:
                            entry = json.loads(line)
                            self.log_view.appendPlainText(self._format_log_entry(entry))
                        except (json.JSONDecodeError, TypeError):
                            continue
        except OSError as exc:
            self.statusBar().showMessage(f"Не удалось прочитать журнал: {exc}")
        return page

    @staticmethod
    def _format_log_entry(entry):
        details = json.dumps(entry.get("данные", {}), ensure_ascii=False, sort_keys=True)
        return (f"[{entry.get('время', 'время неизвестно')}]  "
                f"Модель: {entry.get('модель', 'неизвестна')}  |  "
                f"Статус: {entry.get('результат', '')}\n"
                f"Данные: {details}\n")

    def _write_log(self, model_name, inputs, outcome):
        """Добавить событие в файл и видимый журнал приложения."""
        entry = {
            "время": datetime.now().astimezone().isoformat(timespec="seconds"),
            "модель": model_name,
            "данные": inputs,
            "результат": outcome,
        }
        try:
            with LOG_FILE.open("a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            if hasattr(self, "log_view"):
                self.log_view.appendPlainText(self._format_log_entry(entry))
        except OSError as exc:
            QMessageBox.warning(self, "Ошибка журнала", f"Не удалось сохранить лог:\n{exc}")

    def _prediction_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 22, 26, 22)
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Модель"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(MODEL_FILES.keys())
        model_row.addWidget(self.model_combo, 1)
        layout.addLayout(model_row)

        self.table = QTableWidget(len(self.sample.columns), 2)
        self.table.setHorizontalHeaderLabels(["Название признака", "Значение"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setAlternatingRowColors(True)
        encoder = self.artifacts.get("ordinal_encoder.pkl")
        encoder_names = list(getattr(encoder, "feature_names_in_", []))
        categorical_names = set(encoder_names)
        example = self._example_values()
        for row, name in enumerate(self.sample.columns):
            display_name = str(name)
            if name in categorical_names:
                display_name += f" (например: {example[name]})"
            label = QTableWidgetItem(display_name)
            label.setFlags(label.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, label)
            if name in categorical_names:
                # Категории вводятся текстом; пример в названии помогает понять формат.
                widget = QLineEdit(str(example[name]))
                widget.setPlaceholderText(f"Например: {example[name]}")
            else:
                # Остальные признаки действительно числовые в обучающем CSV.
                widget = QDoubleSpinBox()
                widget.setDecimals(6)
                widget.setRange(-1e12, 1e12)
                widget.setValue(float(example[name]) if len(self.sample) else 0)
            self.fields[name] = widget
            self.table.setCellWidget(row, 1, widget)
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        example = QPushButton("Заполнить пример")
        example.clicked.connect(self.fill_example)
        predict = QPushButton("Предсказать")
        predict.setObjectName("primary")
        predict.clicked.connect(self.predict)
        buttons.addWidget(example)
        buttons.addWidget(predict)
        layout.addLayout(buttons)

        # Карточка результата остаётся внизу вкладки и обновляется после каждого прогноза.
        self.result_card = QFrame()
        self.result_card.setObjectName("predictionCard")
        card_layout = QVBoxLayout(self.result_card)
        card_layout.setContentsMargins(20, 14, 20, 14)
        card_layout.setSpacing(4)
        self.result_heading = QLabel("Результат прогноза")
        self.result_heading.setObjectName("predictionHeading")
        self.result_party = QLabel("Заполните признаки и нажмите «Предсказать»")
        self.result_party.setObjectName("predictionParty")
        self.result_party.setWordWrap(True)
        self.result_code = QLabel("")
        self.result_code.setObjectName("predictionCode")
        card_layout.addWidget(self.result_heading)
        card_layout.addWidget(self.result_party)
        card_layout.addWidget(self.result_code)
        layout.addWidget(self.result_card)
        return page

    def _visualization_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        self.plot_tabs = QTabWidget()
        specs = [
            ("Важность признаков (RFM)", self.plot_rfm),
            ("Распределение классов", self.plot_classes),
            ("Сравнение методов отбора признаков", self.plot_comparison),
            ("Матрица корреляции", self.plot_correlation),
        ]
        for title, draw in specs:
            canvas = PlotCanvas()
            try:
                draw(canvas.figure)
            except Exception as exc:
                ax = canvas.figure.add_subplot(111)
                ax.text(.5, .5, f"Не удалось построить график:\n{exc}", ha="center", va="center", wrap=True)
                ax.axis("off")
            canvas.draw()
            self.plot_tabs.addTab(canvas, title)
        outer.addWidget(self.plot_tabs)
        return page

    def _read_csv(self, relative):
        return pd.read_csv(OUTPUT_DIR / relative)

    def plot_rfm(self, fig):
        data = self._read_csv("rfm_feature_importance.csv").sort_values("importance").tail(15)
        ax = fig.add_subplot(111)
        ax.barh(data["feature"].astype(str), data["importance"], color="#5468e7")
        ax.set_title("Важность признаков (RFM)")
        ax.set_xlabel("Важность")

    def plot_classes(self, fig):
        ax = fig.add_subplot(111)
        if "recip_party" not in self.y_sample:
            raise ValueError("В y_train_sample.csv нет столбца recip_party")
        counts = self.y_sample["recip_party"].dropna().value_counts()
        ax.pie(counts.values, labels=[f"{v} — {n / counts.sum():.1%}" for v, n in counts.items()],
               startangle=90, colors=sns.color_palette("Set2", len(counts)))
        ax.set_title("Распределение классов")

    def plot_comparison(self, fig):
        data = self._read_csv("final_comparison.csv")
        data = data.rename(columns={"LogReg": "LogisticRegression"})
        if "model" in data:
            data["model"] = data["model"].replace({"LogReg": "LogisticRegression"})
        methods = ["все признаки", "RFM", "DFS", "GP"]
        metrics = ["accuracy", "f1_macro"]
        ax = fig.add_subplot(111)
        labels = [m if m != "все признаки" else "все" for m in methods]
        x = np.arange(len(methods))
        width = .18
        for i, model_name in enumerate(data["model"].unique()):
            for j, metric in enumerate(metrics):
                subset = data[data["model"] == model_name].set_index("features")
                vals = [float(subset.loc[m, metric]) if m in subset.index else 0 for m in methods]
                offset = (i * len(metrics) + j - 1.5) * width
                ax.bar(x + offset, vals, width, label=f"{model_name} — {metric}")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Оценка")
        ax.set_title("Сравнение методов отбора признаков")
        ax.legend(fontsize=8, ncol=2)

    def plot_correlation(self, fig):
        numeric = self.sample.select_dtypes(include=np.number)
        if numeric.empty:
            raise ValueError("В X_train_sample.csv нет числовых признаков")
        ax = fig.add_subplot(111)
        sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, ax=ax, annot=False)
        ax.set_title("Матрица корреляции числовых признаков")
        ax.tick_params(axis="x", labelrotation=45)

    def fill_example(self):
        if self.sample.empty:
            return
        first = self._example_values()
        for name, widget in self.fields.items():
            value = first[name]
            if isinstance(widget, QLineEdit):
                widget.setText(str(value))
            else:
                widget.setValue(float(value))

    def _example_values(self):
        """Вернуть первую обучающую строку с категориями в исходном виде."""
        if self.sample.empty:
            return pd.Series(dtype=object)
        # Объектный тип позволяет безопасно заменить числовые ordinal-коды
        # исходными текстовыми значениями в первой строке-примере.
        first = self.sample.iloc[0].astype(object).copy()
        encoder = self.artifacts.get("ordinal_encoder.pkl")
        categorical = list(getattr(encoder, "feature_names_in_", []))
        categorical = [name for name in categorical if name in self.sample.columns]
        if encoder is not None and categorical:
            try:
                decoded = encoder.inverse_transform(self.sample.loc[[0], categorical])[0]
                for name, value in zip(categorical, decoded):
                    first[name] = value
            except Exception as exc:
                raise RuntimeError(f"Не удалось получить пример категорий из энкодера: {exc}") from exc
        return first

    def load_models(self, show_errors=True):
        loaded, errors = [], []
        files = list(MODEL_FILES.values()) + ["ordinal_encoder.pkl", "gp_label_encoder.pkl",
                "rfm_selected_features.pkl", "dfs_selected_features.pkl", "gp_transformer.pkl"]
        for filename in files:
            # Готовые классификаторы находятся отдельно от энкодеров и GP артефактов.
            path = (MODEL_DIR if filename in MODEL_FILES.values() else OUTPUT_DIR) / filename
            if not path.exists():
                # Поддерживаем encoder, который текущий проект сохраняет рядом с CSV.
                if filename == "ordinal_encoder.pkl":
                    path = BASE_DIR / filename
                if not path.exists():
                    errors.append(f"{filename}: файл не найден")
                    continue
            try:
                obj = load_pickle(path)
                self.artifacts[filename] = obj
                if filename in MODEL_FILES.values():
                    self.models[filename] = obj
                loaded.append(filename)
            except Exception as exc:
                errors.append(f"{filename}: {exc}")
        status = f"Загружено моделей: {len(self.models)}/{len(MODEL_FILES)}"
        self.statusBar().showMessage(status)
        if show_errors:
            if errors:
                QMessageBox.warning(self, "Проблемы загрузки", "\n".join(errors))
            else:
                QMessageBox.information(self, "Модели", "Модели и необходимые артефакты загружены.")

    def _input_frame(self):
        row = {}
        encoder = self.artifacts.get("ordinal_encoder.pkl")
        categorical = set(getattr(encoder, "feature_names_in_", []))
        for name, widget in self.fields.items():
            if isinstance(widget, QLineEdit):
                # Не преобразуем текстовые категории в числа, даже если категория
                # внешне состоит только из цифр (например, код NAICS «238»).
                row[name] = widget.text()
            else:
                row[name] = widget.value()
        frame = pd.DataFrame([row], columns=self.sample.columns)
        if categorical:
            cat_cols = [name for name in encoder.feature_names_in_ if name in frame.columns]
            if len(cat_cols) != len(encoder.feature_names_in_):
                raise ValueError("В форме отсутствуют категориальные признаки, ожидаемые энкодером")
            try:
                encoded = encoder.transform(frame[cat_cols].astype(str))
                # Присваиваем столбцы целиком: pandas 3 не разрешает заменить
                # строковые столбцы числами через .loc с сохранением старого dtype.
                for index, name in enumerate(cat_cols):
                    frame[name] = encoded[:, index]
            except Exception as exc:
                raise ValueError(f"Не удалось закодировать категориальные значения: {exc}") from exc
        return frame

    def predict(self):
        title = self.model_combo.currentText()
        filename = MODEL_FILES[title]
        inputs = {}
        for name, widget in self.fields.items():
            inputs[name] = widget.text() if isinstance(widget, QLineEdit) else widget.value()
        if filename not in self.models:
            self.result_party.setText("Модель не загружена")
            self.result_code.setText(f"Файл модели: {filename}")
            self._write_log(title, inputs, f"Ошибка: модель {filename} не загружена")
            return
        try:
            x = self._input_frame()
            if "RFM" in title or "DFS" in title:
                key = "RFM" if "RFM" in title else "DFS"
                columns = self.artifacts.get(SELECTED_FILES[key])
                if columns is None:
                    raise FileNotFoundError(f"Не найден {SELECTED_FILES[key]}")
                x = x.loc[:, list(columns)]
            elif "(GP)" in title:
                transformer = self.artifacts.get("gp_transformer.pkl")
                if transformer is None:
                    raise FileNotFoundError("Не найден gp_transformer.pkl")
                input_cols = list(x.columns)
                expected = getattr(transformer, "n_features_in_", len(input_cols))
                if len(input_cols) != expected and "total_amount" in input_cols and len(input_cols) - 1 == expected:
                    input_cols.remove("total_amount")
                x = transformer.transform(x[input_cols])
            pred = self.models[filename].predict(x)[0]
            label_encoder = self.artifacts.get("gp_label_encoder.pkl")
            if label_encoder is not None:
                # Некоторые сохранённые модели уже возвращают исходные метки
                # ('d', 'r'). Декодируем только числовые классы LabelEncoder.
                classes = getattr(label_encoder, "classes_", [])
                if not any(str(pred) == str(class_name) for class_name in classes):
                    try:
                        encoded_class = int(pred)
                        pred = label_encoder.inverse_transform(
                            np.asarray([encoded_class], dtype=int)
                        )[0]
                    except (TypeError, ValueError, IndexError):
                        # Если модель вернула метку не из LabelEncoder, показываем её
                        # напрямую, вместо ошибки преобразования строки в int.
                        pass
            party_code = str(pred).strip()
            party_name = PARTY_NAMES.get(party_code.lower(), f"Unrecognized party ({party_code})")
            self.result_party.setText(party_name)
            self.result_code.setText(f"Код класса: {party_code} · Модель: {title}")
            self._write_log(title, inputs, f"{party_name} (код: {party_code})")
        except Exception as exc:
            self.result_party.setText("Не удалось выполнить прогноз")
            self.result_code.setText(str(exc))
            self._write_log(title, inputs, f"Ошибка: {exc}")

    def _style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f4faf5; color: #20352a; font-size: 14px; }
            QTabWidget::pane { border: 1px solid #cfe2d3; border-radius: 10px; background: #ffffff; }
            QTabBar::tab { padding: 11px 22px; background: #e5f1e7; color: #315a3d; border-top-left-radius: 8px; border-top-right-radius: 8px; }
            QTabBar::tab:selected { background: #ffffff; color: #26734d; font-weight: 600; border-bottom: 2px solid #3b8f62; }
            QTableWidget { background: #ffffff; alternate-background-color: #f3f9f4; gridline-color: #dceade; border: 1px solid #cfe2d3; }
            QHeaderView::section { background: #e8f3e9; color: #315a3d; padding: 8px; border: 0; font-weight: 600; }
            QPushButton { background: #ffffff; color: #315a3d; border: 1px solid #b9d5bf; border-radius: 7px; padding: 9px 16px; }
            QPushButton:hover { background: #edf7ef; border-color: #62a477; }
            QPushButton#primary { background: #368457; color: white; border: 0; font-weight: 600; }
            QPushButton#primary:hover { background: #2b7048; }
            QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, QPlainTextEdit { background: #ffffff; color: #20352a; border: 1px solid #c8ddcd; border-radius: 5px; padding: 5px; }
            QFrame#predictionCard { background: #ffffff; border: 1px solid #b9d5bf; border-left: 6px solid #368457; border-radius: 10px; }
            QLabel#predictionHeading { color: #52705c; font-size: 13px; font-weight: 600; }
            QLabel#predictionParty { color: #245c3b; font-size: 23px; font-weight: 700; }
            QLabel#predictionCode { color: #668170; font-size: 12px; }
            QStatusBar { background: #e8f3e9; color: #315a3d; }
        """)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
