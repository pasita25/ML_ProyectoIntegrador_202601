import streamlit as st
import pandas as pd
import joblib

# Cargar modelo y codificadores
modelo = joblib.load("modelo_covid_gradient_boosting.pkl")
le_departamento = joblib.load("encoder_departamento.pkl")
le_sexo = joblib.load("encoder_sexo.pkl")

st.title("Predicción de fallecimiento por COVID-19")
st.write("Aplicación basada en un modelo de Machine Learning supervisado.")

# Entradas del usuario
departamento = st.selectbox(
    "Departamento",
    le_departamento.classes_
)

sexo = st.selectbox(
    "Sexo",
    le_sexo.classes_
)

dias_sintomas_diagnostico = st.number_input(
    "Días entre inicio de síntomas y diagnóstico",
    min_value=0,
    max_value=100,
    value=5
)

semana_epidemia_diagnostico = st.number_input(
    "Semana epidemiológica del diagnóstico",
    min_value=1,
    max_value=53,
    value=32
)

year_ages = st.number_input(
    "Edad en años",
    min_value=0,
    max_value=120,
    value=60
)

if st.button("Realizar predicción"):

    nuevo_dato = pd.DataFrame({
        "Nombre departamento": [departamento],
        "Sexo": [sexo],
        "dias_sintomas_diagnostico": [dias_sintomas_diagnostico],
        "semana_epidemia_diagnostico": [semana_epidemia_diagnostico],
        "year_ages": [year_ages]
    })

    # Codificación de variables categóricas
    nuevo_dato["Nombre departamento"] = le_departamento.transform(nuevo_dato["Nombre departamento"])
    nuevo_dato["Sexo"] = le_sexo.transform(nuevo_dato["Sexo"])

    # Predicción
    prediccion = modelo.predict(nuevo_dato)[0]
    probabilidad = modelo.predict_proba(nuevo_dato)[0][1]

    st.subheader("Resultado")

    if prediccion == 1:
        st.error("Predicción: Riesgo de fallecimiento")
    else:
        st.success("Predicción: No fallecimiento")

    st.write(f"Probabilidad estimada de fallecimiento: {probabilidad:.2%}")