import unittest
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


class TestFeatureModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Загружаем одну строку и артефакты подготовки прямо из проекта.
        cls.X = pd.read_csv(ROOT / "X_train_sample.csv")
        cls.row = cls.X.iloc[[0]]
        cls.models = {
            "all": joblib.load(ROOT / "models/rf_all_model.pkl"),
            "rfm": joblib.load(ROOT / "models/rf_rfm_model.pkl"),
            "dfs": joblib.load(ROOT / "models/rf_dfs_model.pkl"),
            "gp": joblib.load(ROOT / "models/rf_gp_model.pkl"),
        }
        cls.rfm_features = joblib.load(ROOT / "output/rfm_selected_features.pkl")
        cls.dfs_features = joblib.load(ROOT / "output/dfs_selected_features.pkl")
        cls.gp_transformer = joblib.load(ROOT / "output/gp_transformer.pkl")

    def predict(self, key):
        # Для каждой модели подаём ровно тот набор признаков, на котором она обучалась.
        if key == "rfm":
            data = self.row[self.rfm_features]
        elif key == "dfs":
            data = self.row[self.dfs_features]
        elif key == "gp":
            data = self.gp_transformer.transform(self.row)
        else:
            data = self.row

        return self.models[key].predict(data)[0]

    def test_all_features_model_predicts(self):
        self.assertIsNotNone(self.predict("all"))

    def test_rfm_model_predicts(self):
        self.assertIsNotNone(self.predict("rfm"))

    def test_dfs_model_predicts(self):
        self.assertIsNotNone(self.predict("dfs"))

    def test_gp_model_predicts(self):
        self.assertIsNotNone(self.predict("gp"))

    def test_predictions_are_not_empty(self):
        for key in self.models:
            with self.subTest(model=key):
                self.assertTrue(str(self.predict(key)).strip())


if __name__ == "__main__":
    unittest.main()
