# Entrega3
# Predicción de reingresos hospitalarios tempranos en pacientes con diabetes

Proyecto final de **Aprendizaje Automático** · Grado en Ingeniería Matemática · Universidad Francisco de Vitoria · Curso 2025–2026

**Autoras:** Alejandra Álvarez, Claudia de la Serna y Catalina Lara

## Descripción

Problema de **clasificación binaria supervisada**: predecir si un episodio hospitalario de un paciente con diabetes terminará en un reingreso en **menos de 30 días** (clase positiva) o no.

Se comparan dos modelos y se estudia la selección de variables:

- **Regresión logística** con ponderación de clases (modelo de referencia).
- **Perceptrón multicapa** (retropropagación) con 8, 32 y 64 neuronas ocultas, entrenado con datos equilibrados por submuestreo.
- **Algoritmo genético** (implementación propia) para seleccionar un subconjunto de variables.

La evaluación se hace siempre **agrupando por paciente** (un mismo paciente nunca está a la vez en entrenamiento y test) y la métrica utilizada es la **sensibilidad** de la clase positiva.

El artículo completo con la metodología y el análisis crítico está en la carpeta `articulo/`.

## Datos

Conjunto *Diabetes 130-US Hospitals for Years 1999–2008* (UCI Machine Learning Repository, licencia CC BY 4.0):
https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

El fichero de datos **no está incluido en el repositorio**. Hay que descargarlo y colocar `diabetic_data.csv` en la misma carpeta que los scripts.

## Estructura del repositorio

| Archivo | Qué hace |
|---|---|
| `preparar_datos.py` | Carga y preprocesa los datos (lo usan los demás scripts; no se ejecuta solo) |
| `analisis_datos.py` | Análisis exploratorio: datos básicos, ausentes, correlaciones y tasa de reingreso según hospitalizaciones previas |
| `entrega2_basico.py` | Primeros modelos: regresión logística y perceptrón multicapa en una partición 80 %/20 % |
| `entrega3_experimentos.py` | Validación cruzada de 5 particiones agrupada por paciente: regresión logística y perceptrón (8, 32 y 64 neuronas) |
| `entrega3_genetico.py` | Algoritmo genético de selección de variables y comparación en test |
| `articulo/` | Artículo final (Word, LaTeX, referencias y figuras) |
| `requirements.txt` | Librerías necesarias |

## Requisitos e instalación

Python 3 (el código se ha ejecutado con Python 3.14). Instalar las librerías:

```
pip install -r requirements.txt
```

## Cómo reproducir los resultados

1. Descargar `diabetic_data.csv` y colocarlo junto a los scripts.
2. Ejecutar, desde esa carpeta y en este orden:

```
python analisis_datos.py
python entrega2_basico.py
python entrega3_experimentos.py
python entrega3_genetico.py
```

Los dos últimos pueden tardar **varios minutos**. Todas las semillas aleatorias están fijadas (`random_state=42` y equivalentes), por lo que los resultados son reproducibles.

Archivos que se generan:

- `analisis_datos.py`: `grafico_hospitalizaciones_previas.png` y `grafico_correlaciones.png`.
- `entrega2_basico.py`: `grafico_readmitted.png`.
- `entrega3_experimentos.py`: `resultados_validacion_cruzada.csv`.
- `entrega3_genetico.py`: `variables_seleccionadas.txt`.

## Resultados principales

Tras excluir los episodios de pacientes fallecidos o derivados a cuidados paliativos quedan 99.343 episodios (11,39 % de reingresos en menos de 30 días) y 110 variables.

**Validación cruzada (5 particiones agrupadas por paciente), sensibilidad media ± desviación típica:**

| Modelo | Sensibilidad |
|---|---|
| Regresión logística | 0,526 ± 0,010 |
| Perceptrón, 8 neuronas | 0,558 ± 0,019 |
| Perceptrón, 32 neuronas | 0,520 ± 0,030 |
| Perceptrón, 64 neuronas | 0,565 ± 0,021 |

**Algoritmo genético (regresión logística, conjunto de test):**

| Variables | Nº de variables | Sensibilidad |
|---|---|---|
| Todas | 110 | 0,522 |
| Seleccionadas por el algoritmo genético | 51 | 0,564 |

## Limitaciones

- Al evaluar solo con la sensibilidad no se mide el coste de las falsas alarmas.
- El algoritmo genético, con la sensibilidad como única función de aptitud, no conservó las variables más informativas (por ejemplo, `number_inpatient`), por lo que su mejora aparente de sensibilidad no debe interpretarse como mejor detección. Se discute en el artículo.
- Los datos proceden de hospitales de Estados Unidos entre 1999 y 2008, y el trabajo es académico y predictivo: no establece relaciones causales ni sustituye la valoración clínica.

## Uso de inteligencia artificial

Se ha utilizado Claude Sonnet 5.5 (Anthropic) como apoyo en la estructuración del código y en la redacción de los documentos. El código ha sido ejecutado por el equipo y los resultados son los obtenidos en esas ejecuciones. El detalle y la reflexión crítica están en el artículo.

## Referencia de los datos

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999–2008*. UCI Machine Learning Repository.
