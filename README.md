markdown
# 🎓 Sistema Predictivo de Retención Estudiantil e Impacto Financiero (EdTech / Educación Superior)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard%20Interactivo-FF4B4B?logo=streamlit&logoColor=white)

## 📌 Resumen Ejecutivo y Problema de Negocio
En instituciones de educación superior y plataformas EdTech, la deserción estudiantil (*Customer Churn*) representa una pérdida directa de ingresos recurrentes y eficiencia operativa. 

Este proyecto desarrolla una solución analítica integral (*end-to-end*) que identifica tempranamente a los estudiantes con alto riesgo de abandono, cuantifica el impacto financiero en riesgo y ofrece un **simulador interactivo de toma de decisiones** para equipos directivos y de bienestar institucional.

---

## 📊 Principales Hallazgos e Impacto Financiero
Sobre una cohorte analizada de **4.424 estudiantes** reales (repositorio UCI Machine Learning):

* **Tasa histórica de deserción:** **32,1 %** (1.421 estudiantes).
* **Impacto financiero estimado:** **\$4.973.500.000 COP** en matrículas perdidas (calculado sobre un valor promedio semestral de \$3.500.000 COP).
* **Potencial de recuperación:** Una estrategia de retención temprana enfocada en rescatar apenas al **25 %** de la población en riesgo permitiría recuperar cerca de **\$1.243 millones COP**.
* **Principales detonantes detectados:**
  1. **Rendimiento en el 2.º semestre:** El número de materias aprobadas y el promedio del segundo corte son los predictores más fuertes de continuidad.
  2. **Estado financiero de la matrícula:** Los estudiantes con mora en sus pagos presentan una tasa de abandono drásticamente superior frente a quienes están al día.
  3. **Inercia del 1.er semestre:** La tasa de aprobación inicial marca la trayectoria de permanencia.

---

## 🤖 Rendimiento del Modelo Predictivo
Se entrenó un clasificador **Random Forest** balanceado (`class_weight="balanced"`) optimizado para maximizar la detección de casos reales de deserción:

* **ROC-AUC Score:** `0.9218` (excelente capacidad de discriminación entre perfiles retenidos y desertores).
* **Recall (Sensibilidad en Deserción):** `81 %` — El modelo logra identificar correctamente a **8 de cada 10 estudiantes** que abandonarán antes de que ocurra la deserción.
* **Exactitud Global (Accuracy):** `87 %`.

---

## 🛠️ Arquitectura del Proyecto

```text
retencion-estudiantil-ml/
├── data/
│   ├── raw/                  # Dataset original sin modificar (UCI ID 697)
│   └── processed/            # Datos limpios con ingeniería de características
├── preparar_datos.py         # Pipeline ETL: extracción vía API, limpieza y KPIs financieros
├── entrenar_modelo.py        # Entrenamiento, validación y serialización del modelo (.pkl)
├── Dashboard.py              # Aplicación web interactiva en Streamlit para gerencia
├── modelo_desercion.pkl      # Modelo entrenado listo para inferencia
├── requirements.txt          # Dependencias del entorno
└── README.md                 # Documentación ejecutiva del proyecto
Usa el código con precaución.

🚀 Cómo Ejecutar el Proyecto Localmente

1. Clonar el repositorio:bash
git clone https://github.com/TU-USUARIO/retencion-estudiantil-ml.git
cd retencion-estudiantil-ml
Usa el código con precaución.
2. Crear y activar entorno virtual:bash
python3 -m venv .venv
source .venv/bin/activate  # En Linux/Mac
Usa el código con precaución.
3. Instalar dependencias:bash
pip install -r requirements.txt
Usa el código con precaución.
4. Ejecutar el flujo completo:bash
python preparar_datos.py
python entrenar_modelo.py
streamlit run Dashboard.py
Usa el código con precaución.

💡 Recomendaciones Accionables para el Negocio

• Alertas tempranas automatizadas: Integrar el modelo al cierre del primer corte académico para activar tutorías preventivas en estudiantes con tasa de aprobación inferior al 60 %.
• Intervención financiera proactiva: Cruzar las alertas académicas con cartera vencida para ofrecer acuerdos de pago flexibles o micro-becas antes de que el estudiante formalice su retiro.
Proyecto desarrollado como parte de mi portafolio de Ciencia de Datos y Analítica de Negocios.