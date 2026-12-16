markdown
# 🎓 Analítica Predictiva de Deserción Estudiantil e Impacto Financiero

[![Abrir App en Vivo](https://img.shields.io/badge/🚀_Ver_Dashboard_en_Vivo-Streamlit_Cloud-FF4B4B?style=for-the-badge)](https://retencion-estudiantil-jago.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App_Activa-success?logo=streamlit&logoColor=white)

## 🌐 Demostración Interactiva
👉 **[Explora el simulador de riesgo en vivo aquí](https://retencion-estudiantil-jago.streamlit.app/)** (no requiere instalación).

---

## 📌 Contexto y Objetivo de Negocio
La deserción temprana en instituciones educativas y plataformas EdTech genera pérdidas directas de ingresos recurrentes. Este proyecto implementa un flujo completo (*end-to-end*) que detecta estudiantes en riesgo de abandono, estima el capital comprometido y brinda una herramienta interactiva para priorizar intervenciones de retención.

---

## 📊 Resultados Clave (Cohorte de 4.424 Estudiantes)
* **Abandono histórico:** **32,1 %** (1.421 casos).
* **Capital en riesgo:** **\$4.973.500.000 COP** en matrículas no percibidas (base semestral de \$3.500.000 COP).
* **Meta de recuperación (25 %):** Retener a una cuarta parte de los perfiles críticos recuperaría **~\$1.243 millones COP**.
* **Variables determinantes:** Desempeño académico en el segundo semestre, estado de pagos al día y tasa de aprobación inicial.

---

## 🤖 Desempeño del Modelo (Random Forest Balanceado)
* **ROC-AUC:** `0.9218`
* **Sensibilidad (Recall en deserción):** `81 %` (detecta 8 de cada 10 casos reales de abandono).
* **Exactitud (Accuracy):** `87 %`

---

## 🛠️ Estructura del Repositorio

```text
retencion-estudiantil-ml/
├── data/               # Datos crudos (UCI ID 697) y procesados
├── preparar_datos.py   # Extracción vía API, limpieza e ingeniería de variables
├── entrenar_modelo.py  # Entrenamiento, métricas y exportación (.pkl)
├── Dashboard.py        # Interfaz gerencial y simulador en Streamlit
├── modelo_desercion.pkl
├── requirements.txt
└── README.md
Usa el código con precaución.

💻 Ejecución Local

bash
git clone https://github.com/jag94dbz/retencion-estudiantil-ml.git
cd retencion-estudiantil-ml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run Dashboard.py
Usa el código con precaución.

💡 Acciones Recomendadas

1. Alertas al primer corte: Activar acompañamiento académico cuando la tasa de aprobación baje del 60 %.
2. Gestión preventiva de cartera: Ofrecer alivios financieros tempranos a estudiantes con mora antes de su retiro formal.
