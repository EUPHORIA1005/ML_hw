from io import BytesIO
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from inference import PriceModel


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TEAL = "#086E68"
ORANGE = "#BA5436"
CATEGORY_LABELS = {
    "Diesel": "Дизель",
    "Petrol": "Бензин",
    "CNG": "Метан (CNG)",
    "LPG": "Сжиженный газ (LPG)",
    "Automatic": "Автомат",
    "Manual": "Механика",
    "Dealer": "Дилер",
    "Individual": "Частный продавец",
    "Trustmark Dealer": "Сертифицированный дилер",
    "First Owner": "Первый владелец",
    "Second Owner": "Второй владелец",
    "Third Owner": "Третий владелец",
    "Fourth & Above Owner": "Четвёртый или последующий владелец",
    "Test Drive Car": "Автомобиль для тест-драйва",
}


@st.cache_resource
def load_model() -> PriceModel:
    return PriceModel.load(ROOT / "model.pickle")


@st.cache_data
def load_training_data() -> pd.DataFrame:
    return pd.read_csv(DATA / "train_eda.csv.gz")


def whole_number(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def select_category(label: str, choices: list, default):
    return st.selectbox(
        label, choices, index=choices.index(default),
        format_func=lambda value: CATEGORY_LABELS.get(value, str(value)),
    )


def show_form(model: PriceModel) -> None:
    categories = model.categories
    with st.form("car_features"):
        first, second, third = st.columns(3)
        with first:
            year = st.number_input("Год выпуска", min_value=1, value=2014, step=1)
            km_driven = st.number_input("Пробег, км", min_value=0, value=70_000, step=1_000)
            mileage = st.number_input("Экономичность, км/л или км/кг", min_value=0.0, value=19.4)
            engine = st.number_input("Объём двигателя, см³", min_value=1, value=1_248, step=50)
        with second:
            max_power = st.number_input("Мощность, bhp", min_value=0.0, value=82.0)
            seats = select_category("Число мест", categories["seats"], 5)
            fuel = select_category("Топливо", categories["fuel"], "Diesel")
        with third:
            transmission = select_category("Коробка передач", categories["transmission"], "Manual")
            seller_type = select_category("Тип продавца", categories["seller_type"], "Individual")
            owner = select_category("История владения", categories["owner"], "First Owner")
        submitted = st.form_submit_button("Рассчитать цену", type="primary")

    if submitted:
        car = {
            "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine,
            "max_power": max_power, "seats": seats, "fuel": fuel, "transmission": transmission,
            "seller_type": seller_type, "owner": owner,
        }
        prediction = model.predict(pd.DataFrame([car]))[0]
        st.metric("Прогноз цены", whole_number(prediction))
        if prediction <= 0:
            st.warning("Для этого сочетания признаков модель выдала неположительную цену.")


def show_batch(model: PriceModel) -> None:
    example = (DATA / "example.csv").read_bytes()
    st.caption("Используйте названия столбцов из примера. Поддерживаются CSV в UTF-8 с запятой или точкой с запятой.")
    st.download_button("Скачать пример CSV", example, file_name="example.csv", mime="text/csv")
    uploaded = st.file_uploader("CSV с характеристиками автомобилей", type="csv")
    if uploaded is None and not st.checkbox("Попробовать на примере"):
        return

    try:
        file = uploaded.getvalue() if uploaded is not None else example
        rows = pd.read_csv(BytesIO(file), sep=None, engine="python", encoding="utf-8-sig")
        if not isinstance(rows.index, pd.RangeIndex):
            raise ValueError("В некоторых строках CSV больше полей, чем в заголовке.")
        predictions = model.predict(rows)
    except UnicodeDecodeError:
        st.error("Сохраните CSV в кодировке UTF-8 и загрузите его снова.")
        return
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error("Не удалось прочитать CSV. Проверьте заголовок и число полей в строках.")
        return
    except ValueError as error:
        st.error(str(error))
        return

    result = rows.assign(predicted_price=predictions.round(2))
    st.write(f"Прогнозов: **{len(result)}**")
    if (predictions <= 0).any():
        st.warning("Среди прогнозов есть неположительные цены. Они оставлены в таблице для проверки.")
    st.dataframe(result, hide_index=True)
    st.download_button(
        "Скачать прогнозы CSV", result.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions.csv", mime="text/csv", type="primary",
    )


def show_eda() -> None:
    data = load_training_data()
    count, price, year = st.columns(3)
    count.metric("Автомобилей в train", whole_number(len(data)))
    price.metric("Медианная цена", whole_number(data["selling_price"].median()))
    year.metric("Медианный год выпуска", str(int(data["year"].median())))

    limit = data["selling_price"].quantile(0.99)
    trim = st.toggle("Гистограмма и диаграмма рассеяния до 99-го процентиля цены", value=True)
    visible = data.loc[data["selling_price"].le(limit)] if trim else data
    if trim:
        st.caption(f"На этих двух графиках показаны цены до {whole_number(limit)}. Медианы рассчитаны по всей выборке.")

    left, right = st.columns(2)
    with left:
        st.subheader("Распределение цен")
        counts, edges = np.histogram(visible["selling_price"], bins=36)
        bins = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
        histogram = alt.Chart(bins).mark_bar(color=TEAL).encode(
            x=alt.X("start:Q", bin="binned", title="Цена", axis=alt.Axis(format="~s")),
            x2="end:Q",
            y=alt.Y("count:Q", title="Автомобилей"),
            tooltip=[alt.Tooltip("start:Q", title="От", format=",.0f"),
                     alt.Tooltip("end:Q", title="До", format=",.0f"),
                     alt.Tooltip("count:Q", title="Автомобилей")],
        ).properties(height=290)
        st.altair_chart(histogram, width="stretch")
    with right:
        st.subheader("Цена по типу коробки")
        groups = data.groupby("transmission")["selling_price"].agg(median="median", count="size").reset_index()
        groups["transmission"] = groups["transmission"].map(CATEGORY_LABELS)
        bars = alt.Chart(groups).mark_bar(color=TEAL, size=34).encode(
            x=alt.X("median:Q", title="Медианная цена", axis=alt.Axis(format="~s")),
            y=alt.Y("transmission:N", title=None, sort="-x"),
            tooltip=[alt.Tooltip("transmission:N", title="Коробка"),
                     alt.Tooltip("median:Q", title="Медиана", format=",.0f"),
                     alt.Tooltip("count:Q", title="Автомобилей")],
        ).properties(height=225)
        st.altair_chart(bars, width="stretch")
        st.caption("В выборке медиана у автомобилей с автоматом выше. На цену также влияют год, марка и мощность.")

    st.subheader("Мощность и цена")
    points = visible.sample(n=min(len(visible), 2_000), random_state=42)
    scatter = alt.Chart(points).mark_circle(color=TEAL, size=26, opacity=0.27).encode(
        x=alt.X("max_power:Q", title="Мощность, bhp"),
        y=alt.Y("selling_price:Q", title="Цена", axis=alt.Axis(format="~s")),
        tooltip=[alt.Tooltip("max_power:Q", title="Мощность, bhp"),
                 alt.Tooltip("selling_price:Q", title="Цена", format=",.0f"),
                 alt.Tooltip("year:O", title="Год выпуска")],
    ).properties(height=330)
    st.altair_chart(scatter, width="stretch")
    st.caption(f"Показаны {whole_number(len(points))} случайных строк. С увеличением мощности цена обычно растёт.")


def show_coefficients(model: PriceModel) -> None:
    weights = model.coefficients()
    st.subheader("Веса Ridge")
    st.caption("Коэффициенты отражают изменение прогноза при изменении одного стандартизированного признака на одно стандартное отклонение при прочих равных.")
    show_all = st.checkbox(f"Показать все {len(weights)} коэффициента")
    visible = weights if show_all else weights.head(12)
    bars = alt.Chart(visible).mark_bar().encode(
        x=alt.X("weight:Q", title="Коэффициент", axis=alt.Axis(format="~s")),
        y=alt.Y(
            "feature:N", title=None, sort=visible["feature"].tolist(),
            axis=alt.Axis(labelLimit=260, labelOverlap=False, labelPadding=8),
        ),
        color=alt.condition("datum.weight >= 0", alt.value(TEAL), alt.value(ORANGE)),
        tooltip=[alt.Tooltip("feature:N", title="Признак"),
                 alt.Tooltip("weight:Q", title="Вес", format=",.2f")],
    )
    zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#5A696D").encode(x="zero:Q")
    st.altair_chart((bars + zero).properties(height=30 * len(visible)), width="stretch")
    st.caption("Бирюзовый — положительный вес, терракотовый — отрицательный. Для категорий показаны веса One-Hot-индикаторов.")


def main() -> None:
    st.set_page_config(page_title="Оценка стоимости автомобиля", layout="wide")
    st.title("Оценка стоимости автомобиля")
    st.write("Рассчитайте цену по характеристикам автомобиля или загрузите CSV для пакетного прогноза.")

    model = load_model()
    prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Анализ данных", "Коэффициенты"])
    with prediction_tab:
        st.caption("Цены выводятся в единицах исходного датасета. На тестовой выборке 26,9% прогнозов попали в диапазон ±10% от реальной цены.")
        form_tab, csv_tab = st.tabs(["Один автомобиль", "Загрузка CSV"])
        with form_tab:
            show_form(model)
        with csv_tab:
            show_batch(model)
    with eda_tab:
        show_eda()
    with weights_tab:
        show_coefficients(model)


if __name__ == "__main__":
    main()
