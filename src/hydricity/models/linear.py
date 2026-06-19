from pathlib import Path
from typing import Dict, List, Optional

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


class LinearHydricityRegressor:
    """Linear regression model for tabular hydricity features."""

    def __init__(
        self,
        feature_columns: Optional[List[str]] = None,
        target_column: str = "hydricity",
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.model = LinearRegression()

    def fit(self, df: pd.DataFrame) -> Dict[str, float]:
        features = self.feature_columns or _numeric_feature_columns(df, self.target_column)
        data = df[[*features, self.target_column]].apply(pd.to_numeric, errors="coerce").dropna()
        if data.empty:
            raise ValueError("No valid rows after dropping missing linear-regression features.")

        self.feature_columns = features
        X_train, X_test, y_train, y_test = train_test_split(
            data[features],
            data[self.target_column],
            test_size=self.test_size,
            random_state=self.random_state,
        )
        self.model.fit(X_train, y_train)
        return self.evaluate(X_test, y_test)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        pred = self.model.predict(X[self.feature_columns])
        residuals = y.to_numpy() - pred
        return {
            "n": int(len(y)),
            "mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)) if len(y) > 1 else float("nan"),
            "residual_variance": float(np.var(residuals, ddof=1)) if len(y) > 1 else float("nan"),
        }

    def evaluate_dataframe(self, df: pd.DataFrame) -> Dict[str, float]:
        data = df[[*self.feature_columns, self.target_column]].apply(pd.to_numeric, errors="coerce").dropna()
        if data.empty:
            raise ValueError("No valid rows to evaluate.")
        return self.evaluate(data[self.feature_columns], data[self.target_column])

    def coefficients(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": self.feature_columns, "coefficient": self.model.coef_})

    def save_outputs(self, output_dir: Path, metrics: Dict[str, Dict[str, float]], train_table: pd.DataFrame) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        train_table.to_csv(output_dir / "train_table.csv", index=False)
        self.coefficients().to_csv(output_dir / "coefficients.csv", index=False)
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
        with open(output_dir / "equation.txt", "w", encoding="utf-8") as file:
            file.write(self.equation() + "\n")

    def equation(self) -> str:
        terms = [f"{coef:.6g}*{name}" for coef, name in zip(self.model.coef_, self.feature_columns)]
        return "hydricity = " + " + ".join(terms) + f" + {self.model.intercept_:.6g}"


def _numeric_feature_columns(df: pd.DataFrame, target_column: str) -> List[str]:
    excluded = {"folder", "molecule", "method", target_column}
    return [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(pd.to_numeric(df[col], errors="coerce"))
    ]
