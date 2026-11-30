# Preparación de datos (la usan los otros dos scripts)
# Hace lo mismo que en la Entrega 2: quita fallecidos/paliativos,
# crea la variable objetivo y convierte el texto en columnas 0/1.

import pandas as pd


def cargar_datos():
    df = pd.read_csv("diabetic_data.csv", na_values="?", low_memory=False)

    # Quitar pacientes que fallecieron o fueron a cuidados paliativos
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    df = df.reset_index(drop=True)

    y = (df["readmitted"] == "<30").astype(int)   # 1 = reingreso en <30 días
    grupos = df["patient_nbr"]                    # para no mezclar pacientes

    X = df.drop(columns=["readmitted", "encounter_id", "patient_nbr",
                         "weight", "payer_code", "medical_specialty",
                         "diag_1", "diag_2", "diag_3"])
    X = pd.get_dummies(X, dtype=int)
    return X, y, grupos
