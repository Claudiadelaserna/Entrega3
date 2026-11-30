# Análisis de datos (versión corta) - Diabetes 130-US Hospitals
# Pon diabetic_data.csv en la misma carpeta y ejecuta: python analisis_datos.py

import pandas as pd
import matplotlib.pyplot as plt

# 1. Cargar y quitar fallecidos/paliativos (no pueden reingresar)
df = pd.read_csv("diabetic_data.csv", na_values="?", low_memory=False)
df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
df["reingreso_30"] = (df["readmitted"] == "<30").astype(int)

# 2. Datos básicos
print("Episodios:", len(df))
print("Pacientes distintos:", df["patient_nbr"].nunique())
print("Reingresos <30 días:", round(df["reingreso_30"].mean() * 100, 2), "%")

# 3. Valores ausentes (solo los 5 peores)
print("\nMás valores ausentes (%):")
print((df.isna().mean() * 100).round(1).sort_values(ascending=False).head(5))

# 4. Correlación de las variables numéricas con el reingreso
numericas = ["time_in_hospital", "num_lab_procedures", "num_procedures",
             "num_medications", "number_outpatient", "number_emergency",
             "number_inpatient", "number_diagnoses"]
corr = df[numericas + ["reingreso_30"]].corr()["reingreso_30"].drop("reingreso_30")
corr = corr.sort_values(ascending=False)
print("\nCorrelación con el reingreso:")
print(corr.round(3))

# 5. Tasa de reingreso según hospitalizaciones previas
grupo = df["number_inpatient"].clip(upper=5)
tasa = (df.groupby(grupo)["reingreso_30"].mean() * 100).round(1)
print("\n% de reingreso según hospitalizaciones previas (5 = 5 o más):")
print(tasa)

# 6. Dos gráficos
plt.figure(figsize=(6, 4))
plt.bar(tasa.index.astype(str), tasa.values)
plt.xlabel("Hospitalizaciones previas (5 = 5 o más)")
plt.ylabel("% de reingresos <30 días")
plt.title("Reingreso según hospitalizaciones previas")
plt.tight_layout()
plt.savefig("grafico_hospitalizaciones_previas.png")
plt.close()

plt.figure(figsize=(7, 4))
plt.barh(corr.index[::-1], corr.values[::-1])
plt.xlabel("Correlación con el reingreso <30 días")
plt.title("Variables numéricas y reingreso")
plt.tight_layout()
plt.savefig("grafico_correlaciones.png")
plt.close()
