from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Analítica de Retención e Impacto Financiero",
    page_icon="🎓",
    layout="wide",
)

base_dir = Path(__file__).resolve().parent


@st.cache_data
def cargar_datos():
    # Busca los datos limpios en la carpeta actual o en la subcarpeta EdTech
    ruta_1 = base_dir / "data" / "processed" / "estudiantes_limpio.csv"
    ruta_2 = base_dir / "EdTech" / "data" / "processed" / "estudiantes_limpio.csv"
    ruta_final = ruta_1 if ruta_1.exists() else ruta_2
    return pd.read_csv(ruta_final)


@st.cache_resource
def cargar_modelo():
    return joblib.load(base_dir / "modelo_desercion.pkl")


df = cargar_datos()
artefacto = cargar_modelo()
modelo = artefacto["modelo"]
features = artefacto["features"]
importancias = artefacto["importancias"]

# --- ENCABEZADO EJECUTIVO ---
st.title("🎓 Sistema Predictivo de Retención Estudiantil e Impacto Financiero")
st.markdown(
    "Herramienta de analítica avanzada para identificar factores tempranos de abandono, "
    "cuantificar ingresos en riesgo y priorizar intervenciones de retención."
)

# --- SECCIÓN 1: KPIs DE NEGOCIO ---
st.subheader("1. Resumen Ejecutivo e Impacto Financiero")

col1, col2, col3, col4 = st.columns(4)
total_estudiantes = len(df)
tasa_desercion = df["desercion"].mean() * 100
ingreso_perdido = df["ingreso_en_riesgo_cop"].sum()
ahorro_potencial = ingreso_perdido * 0.25  # Meta conservadora: retener al 25%

col1.metric("Estudiantes Analizados", f"{total_estudiantes:,}")
col2.metric("Tasa Histórica de Deserción", f"{tasa_desercion:.1f}%")
col3.metric("Ingresos Perdidos (COP)", f"${ingreso_perdido / 1e6:,.0f} M")
col4.metric(
    "Ahorro Proyectado (Meta 25%)",
    f"${ahorro_potencial / 1e6:,.0f} M",
    delta="Retención temprana",
)

st.divider()

# --- SECCIÓN 2: FACTORES CLAVE Y ANÁLISIS FINANCIERO ---
col_izq, col_der = st.columns(2)

with col_izq:
    st.subheader("2. Principales Detonantes de Deserción")
    st.caption("Importancia relativa según modelo Random Forest (ROC-AUC: 0.92)")
    top_factores = importancias.head(8).sort_values(ascending=True)
    st.bar_chart(top_factores, horizontal=True)

with col_der:
    st.subheader("3. Impacto del Estado de Matrícula en el Abandono")
    st.caption("Tasa de deserción (%) según si el estudiante tiene sus pagos al día")
    resumen_pagos = (
        df.groupby("matricula_al_dia")["desercion"].mean().mul(100).round(1)
    )
    resumen_pagos.index = ["Con Mora en Matrícula", "Matrícula al Día"]
    st.bar_chart(resumen_pagos)

st.divider()

# --- SECCIÓN 3: SIMULADOR DE RIESGO EN VIVO ---
st.subheader("4. Simulador Predictivo de Riesgo Individual")
st.markdown(
    "Ajusta el perfil académico y financiero de un estudiante para estimar su probabilidad de abandono:"
)

c1, c2, c3 = st.columns(3)

with c1:
    matricula_al_dia = st.selectbox(
        "¿Matrícula al día?", options=[1, 0], format_func=lambda x: "Sí" if x == 1 else "No (En mora)"
    )
    tiene_deuda = st.selectbox(
        "¿Tiene deudas previas?", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Sí"
    )
    tiene_beca = st.selectbox(
        "¿Cuenta con beca?", options=[0, 1], format_func=lambda x: "No" if x == 0 else "Sí"
    )
    jornada_diurna = st.selectbox(
        "Jornada", options=[1, 0], format_func=lambda x: "Diurna" if x == 1 else "Nocturna"
    )
    edad_ingreso = st.slider("Edad al ingresar", min_value=17, max_value=60, value=20)

with c2:
    nota_previa = st.slider("Nota de admisión (0 - 200)", min_value=90.0, max_value=190.0, value=130.0)
    materias_inscritas_s1 = st.number_input("Materias inscritas (Semestre 1)", min_value=1, max_value=12, value=6)
    materias_aprobadas_s1 = st.number_input(
        "Materias aprobadas (Semestre 1)", min_value=0, max_value=12, value=5
    )
    promedio_s1 = st.slider("Promedio Semestre 1 (0 - 20)", min_value=0.0, max_value=20.0, value=12.5)

with c3:
    materias_inscritas_s2 = st.number_input("Materias inscritas (Semestre 2)", min_value=1, max_value=12, value=6)
    materias_aprobadas_s2 = st.number_input(
        "Materias aprobadas (Semestre 2)", min_value=0, max_value=12, value=5
    )
    promedio_s2 = st.slider("Promedio Semestre 2 (0 - 20)", min_value=0.0, max_value=20.0, value=12.5)

# Calcular variables derivadas automáticamente
tasa_aprobacion_s1 = round(materias_aprobadas_s1 / max(materias_inscritas_s1, 1), 2)
caida_rendimiento = round(promedio_s2 - promedio_s1, 2)

entrada = pd.DataFrame(
    [
        {
            "jornada_diurna": jornada_diurna,
            "nota_previa": nota_previa,
            "tiene_deuda": tiene_deuda,
            "matricula_al_dia": matricula_al_dia,
            "tiene_beca": tiene_beca,
            "edad_ingreso": edad_ingreso,
            "materias_inscritas_s1": materias_inscritas_s1,
            "materias_aprobadas_s1": materias_aprobadas_s1,
            "promedio_s1": promedio_s1,
            "tasa_aprobacion_s1": tasa_aprobacion_s1,
            "materias_inscritas_s2": materias_inscritas_s2,
            "materias_aprobadas_s2": materias_aprobadas_s2,
            "promedio_s2": promedio_s2,
            "caida_rendimiento": caida_rendimiento,
        }
    ]
)[features]

prob_desercion = modelo.predict_proba(entrada)[0][1] * 100

st.markdown("### Resultado del Diagnóstico:")
if prob_desercion >= 60:
    st.error(
        f"🚨 **RIESGO ALTO ({prob_desercion:.1f}% de probabilidad de deserción)** — "
        "Acción recomendada: Activar tutoría académica urgente y plan de financiación/alivio de matrícula."
    )
elif prob_desercion >= 35:
    st.warning(
        f"⚠️ **RIESGO MODERADO ({prob_desercion:.1f}% de probabilidad de deserción)** — "
        "Acción recomendada: Seguimiento preventivo con consejería estudiantil."
    )
else:
    st.success(
        f"✅ **RIESGO BAJO ({prob_desercion:.1f}% de probabilidad de deserción)** — "
        "El perfil muestra alta probabilidad de continuidad académica."
    )
