from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split


def entrenar():
    base_dir = Path(__file__).resolve().parent
    ruta_datos = base_dir / "data" / "processed" / "estudiantes_limpio.csv"

    df = pd.read_csv(ruta_datos)

    features = [
        "jornada_diurna",
        "nota_previa",
        "tiene_deuda",
        "matricula_al_dia",
        "tiene_beca",
        "edad_ingreso",
        "materias_inscritas_s1",
        "materias_aprobadas_s1",
        "promedio_s1",
        "tasa_aprobacion_s1",
        "materias_inscritas_s2",
        "materias_aprobadas_s2",
        "promedio_s2",
        "caida_rendimiento",
    ]

    X = df[features]
    y = df["desercion"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    modelo = RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
    )
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]

    print(f"ROC-AUC en prueba: {roc_auc_score(y_test, y_prob):.4f}\n")
    print(classification_report(y_test, y_pred, target_names=["Retenido", "Deserta"]))

    # Guardar el modelo, las variables y la importancia de cada factor
    importancias = pd.Series(
        modelo.feature_importances_, index=features
    ).sort_values(ascending=False)

    ruta_modelo = base_dir / "modelo_desercion.pkl"
    joblib.dump(
        {"modelo": modelo, "features": features, "importancias": importancias},
        ruta_modelo,
    )
    print(f"Modelo guardado exitosamente en: {ruta_modelo}")


if __name__ == "__main__":
    entrenar()