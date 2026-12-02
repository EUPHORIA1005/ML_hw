import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


NUMERIC_COLUMNS = ("year", "km_driven", "mileage", "engine", "max_power", "seats")
INTEGER_COLUMNS = ("year", "engine", "seats")
UNIT_SUFFIXES = {"mileage": ("kmpl", "km/kg"), "engine": ("cc",), "max_power": ("bhp",)}


@dataclass(frozen=True)
class PriceModel:
    pipeline: Pipeline
    medians: pd.Series
    columns: list[str]

    @classmethod
    def load(cls, path: Path) -> "PriceModel":
        with path.open("rb") as file:
            artifact = pickle.load(file)
        return cls(artifact["pipeline"], artifact["medians"], artifact["feature_columns"])

    @property
    def categories(self) -> dict[str, list]:
        preprocessor = self.pipeline.named_steps["columntransformer"]
        encoder = preprocessor.named_transformers_["onehot"]
        return {column: values.tolist() for column, values in zip(encoder.feature_names_in_, encoder.categories_)}

    def prepare(self, source: pd.DataFrame) -> pd.DataFrame:
        source = source.rename(columns=lambda name: str(name).strip().removeprefix("\ufeff").strip())
        repeated = source.columns[source.columns.duplicated()].intersection(self.columns)
        if len(repeated):
            raise ValueError("В CSV повторяются столбцы: " + ", ".join(repeated) + ".")
        missing_columns = [column for column in self.columns if column not in source.columns]
        if missing_columns:
            raise ValueError("В CSV отсутствуют столбцы: " + ", ".join(missing_columns) + ".")
        if source.empty:
            raise ValueError("В CSV нет строк с автомобилями.")

        features = source.loc[:, self.columns].reset_index(drop=True).copy()
        categories = self.categories
        for column in self.columns:
            values = features[column].astype("string").str.strip().str.lower()
            if column in NUMERIC_COLUMNS:
                data = parse_numeric(values, column, self.medians[column])
                if column == "seats":
                    check_rows(~data.isin(categories[column]), column, "указано неизвестное число мест")
            else:
                by_lowercase = {value.lower(): value for value in categories[column]}
                data = values.map(by_lowercase)
                check_rows(data.isna(), column, "допустимые значения: " + ", ".join(categories[column]))
            features[column] = data
        return features

    def predict(self, source: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(self.prepare(source))

    def coefficients(self) -> pd.DataFrame:
        names = self.pipeline.named_steps["columntransformer"].get_feature_names_out()
        weights = self.pipeline.named_steps["ridge"].coef_
        return pd.DataFrame({"feature": names, "weight": weights}).sort_values(
            "weight", key=abs, ascending=False
        )


def check_rows(invalid: pd.Series, column: str, reason: str) -> None:
    rows = np.flatnonzero(invalid.to_numpy())
    if rows.size:
        positions = ", ".join(str(row + 1) for row in rows[:5])
        suffix = f" и ещё {rows.size - 5}" if rows.size > 5 else ""
        raise ValueError(f"Столбец `{column}`, строки данных {positions}{suffix}: {reason}.")


def parse_numeric(values: pd.Series, column: str, median: float) -> pd.Series:
    units = UNIT_SUFFIXES.get(column)
    if units:
        unit_pattern = "|".join(map(re.escape, units))
        values = values.str.replace(rf"\s*(?:{unit_pattern})$", "", regex=True).str.strip()
    values = values.str.replace(",", ".", regex=False).replace("", pd.NA)
    numbers = pd.to_numeric(values, errors="coerce").astype(float)
    check_rows(values.notna() & ~np.isfinite(numbers), column, "ожидается число")
    numbers = numbers.fillna(median)
    check_rows(numbers.lt(0), column, "значение не может быть отрицательным")
    if column in INTEGER_COLUMNS:
        invalid = numbers.le(0) | numbers.ge(2**63) | numbers.mod(1).ne(0)
        check_rows(invalid, column, "ожидается положительное целое число")
        return numbers.astype(int)
    return numbers
