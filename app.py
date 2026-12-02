import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure


def predict_price(avto, zagruzka):
    X_novye = pd.DataFrame([avto]).fillna(zagruzka['mediany'])
    X_novye[['engine', 'seats']] = X_novye[['engine', 'seats']].astype(int)
    X_novye = pd.get_dummies(X_novye, columns=zagruzka['cat_priznaki'], dtype=int)
    # оставляем те же столбцы, что были в train
    X_novye = X_novye.reindex(columns=zagruzka['columns'], fill_value=0)
    X_novye = zagruzka['scaler'].transform(X_novye)
    return zagruzka['model'].predict(X_novye)[0]


papka = Path(__file__).resolve().parent
with open(papka / 'model.pickle', 'rb') as f:
    zagruzka = pickle.load(f)

st.set_page_config(page_title='Цена автомобиля', page_icon='🚗')
st.title('Цена автомобиля')
st.caption('Прогноз Ridge на данных о подержанных машинах')
tab_prognoz, tab_eda, tab_koef = st.tabs(['Прогноз', 'Графики', 'Коэффициенты'])

with tab_prognoz:
    st.write('В форме уже стоит пример. Можно посчитать цену или ввести свои данные.')

    with st.form('avto'):
        left, right = st.columns(2)
        with left:
            year = st.number_input('Год выпуска', 1983, 2020, 2010)
            km_driven = st.number_input('Пробег, км', min_value=0, value=168000, step=1000)
            engine = st.number_input('Объём двигателя, см³', min_value=1, value=2498)
            max_power = st.number_input('Мощность, bhp', min_value=0.0, value=112.0)
            mileage = st.number_input('Км на литр или кг топлива', min_value=0.0, value=14.0, step=0.1)
        with right:
            fuel = st.selectbox('Топливо', ['Diesel', 'Petrol', 'CNG', 'LPG'])
            seller = st.selectbox('Продавец', ['Individual', 'Dealer', 'Trustmark Dealer'])
            transmission = st.selectbox('Коробка передач', ['Manual', 'Automatic'])
            owner = st.selectbox('Владелец', [
                'First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car'
            ])
            seats = st.selectbox('Количество мест', [2, 4, 5, 6, 7, 8, 9, 10, 14], index=4)
        poschitat = st.form_submit_button('Посчитать цену', type='primary')

    if poschitat:
        avto = {
            'year': year, 'km_driven': km_driven, 'engine': engine,
            'max_power': max_power, 'mileage': mileage, 'fuel': fuel,
            'seller_type': seller, 'transmission': transmission, 'owner': owner, 'seats': seats
        }
        st.session_state['cena'] = predict_price(avto, zagruzka)

    if 'cena' in st.session_state:
        cena = st.session_state['cena']
        if cena <= 0:
            st.warning('Модель посчитала неположительную цену. Такой прогноз использовать нельзя.')
        st.metric('Прогноз цены', f'{cena:,.2f}'.replace(',', ' ').replace('.', ','))
        st.caption('Цена в тех же единицах, что и в исходных данных.')

    st.caption('На test 26,9% прогнозов попали в пределах ±10% от реальной цены.')

with tab_eda:
    with open(papka / 'eda_data.json', encoding='utf-8') as f:
        eda = json.load(f)
    st.caption(f"Графики по train после удаления дублей ({eda['rows']} строк).")

    st.subheader('Распределение цен')
    ceny = pd.DataFrame(eda['histogram'])
    ceny['from_price'] = ceny['from_price'] / 1e6
    if st.checkbox('Показать весь диапазон цен'):
        st.caption('Шаг по цене 250 тыс.')
    else:
        ceny = ceny[ceny['from_price'] < 3]
        st.caption('Показаны цены до 3 млн, шаг 250 тыс.')
    st.bar_chart(ceny, x='from_price', y='count', x_label='Цена от, млн',
                 y_label='Количество машин', height=265)

    st.subheader('Цена и мощность')
    moshnost = pd.DataFrame(eda['power'])
    moshnost['median_price'] = moshnost['median_price'] / 1e6
    st.bar_chart(moshnost, x='from_power', y='median_price', x_label='Мощность от, bhp',
                 y_label='Медиана цены, млн', height=265)
    st.caption('Шаг 25 bhp. Показаны группы, где есть хотя бы 10 машин.')

    st.subheader('Цена по коробке передач')
    korobka = pd.DataFrame(eda['gearboxes'])
    korobka['transmission'] = korobka['transmission'].replace({'Manual': 'Механика', 'Automatic': 'Автомат'})
    korobka['median_price'] = korobka['median_price'] / 1e6
    st.bar_chart(korobka, x='transmission', y='median_price', x_label='Коробка передач',
                 y_label='Медиана цены, млн', height=265)
    st.caption('Медиана у автоматов выше. По графику нельзя сказать, что причина именно в коробке.')

with tab_koef:
    st.write('Коэффициенты Ridge после стандартизации признаков.')
    koef = pd.DataFrame({'priznak': zagruzka['columns'], 'koef': zagruzka['model'].coef_})
    koef['abs_koef'] = koef['koef'].abs()
    koef = koef.sort_values('abs_koef')
    cveta = ['tab:orange' if ves < 0 else 'tab:blue' for ves in koef['koef']]

    fig = Figure(figsize=(8, 7))
    ax = fig.subplots()
    ax.barh(koef['priznak'], koef['koef'], color=cveta)
    ax.axvline(0, color='gray', linewidth=1)
    ax.set_xlabel('Коэффициент')
    fig.tight_layout()
    st.pyplot(fig)
    st.caption('У каждого категориального признака после OneHot есть одна базовая категория.')
