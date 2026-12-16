from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo


def descargar_y_limpiar():
    print("Descargando dataset real desde la API oficial de UCI (ID 697)...")
    dataset = fetch_ucirepo(id=697)

    # Unir variables predictoras (features) y variable objetivo (targets)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)

    # Crear carpetas relativas a la ubicación de este script
    base_dir = Path(__file__).resolve().parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Guardar copia cruda intacta
    ruta_raw = raw_dir / "estudiantes_raw.csv"
    df.to_csv(ruta_raw, index=False)
    print(f"Dataset crudo guardado: {df.shape[0]} filas, {df.shape[1]} columnas.")

    # Limpiar posibles espacios o tabulaciones en nombres originales
    df.columns = [c.strip() for c in df.columns]

    # Seleccionar y renombrar variables clave al español para negocio
    columnas_clave = {
        "Application mode": "modo_admision",
        "Course": "programa_academico",
        "Daytime/evening attendance": "jornada_diurna",
        "Previous qualification (grade)": "nota_previa",
        "Displaced": "desplazado_ciudad",
        "Debtor": "tiene_deuda",
        "Tuition fees up to date": "matricula_al_dia",
        "Gender": "genero",
        "Scholarship holder": "tiene_beca",
        "Age at enrollment": "edad_ingreso",
        "Curricular units 1st sem (enrolled)": "materias_inscritas_s1",
        "Curricular units 1st sem (approved)": "materias_aprobadas_s1",
        "Curricular units 1st sem (grade)": "promedio_s1",
        "Curricular units 2nd sem (enrolled)": "materias_inscritas_s2",
        "Curricular units 2nd sem (approved)": "materias_aprobadas_s2",
        "Curricular units 2nd sem (grade)": "promedio_s2",
        "Unemployment rate": "tasa_desempleo_macro",
        "Inflation rate": "tasa_inflacion_macro",
        "Target": "estado_final",
    }

    df_limpio = df[list(columnas_clave.keys())].rename(columns=columnas_clave).copy()

    # Variable objetivo binaria: 1 = Deserta (Churn), 0 = Continúa o se gradúa
    df_limpio["desercion"] = (df_limpio["estado_final"] == "Dropout").astype(int)

    # Variables de negocio (Feature Engineering)
    df_limpio["tasa_aprobacion_s1"] = (
        df_limpio["materias_aprobadas_s1"]
        / df_limpio["materias_inscritas_s1"].replace(0, 1)
    ).round(2)

    df_limpio["caida_rendimiento"] = (
        df_limpio["promedio_s2"] - df_limpio["promedio_s1"]
    ).round(2)

    # Simulación financiera: valor promedio de matrícula semestral ($3.500.000 COP)
    VALOR_MATRICULA = 3_500_000
    df_limpio["ingreso_en_riesgo_cop"] = df_limpio["desercion"] * VALOR_MATRICULA

    ruta_limpio = processed_dir / "estudiantes_limpio.csv"
    df_limpio.to_csv(ruta_limpio, index=False)

    print(f"Datos limpios guardados en: {ruta_limpio}")
    print(f"Tasa global de deserción: {df_limpio['desercion'].mean():.1%}")
    print(
        f"Ingreso total perdido por deserción: ${df_limpio['ingreso_en_riesgo_cop'].sum():,.0f} COP"
    )


if __name__ == "__main__":
    descargar_y_limpiar()