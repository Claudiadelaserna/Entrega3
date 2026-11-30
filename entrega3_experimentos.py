import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import recall_score
from preparar_datos import cargar_datos

warnings.filterwarnings("ignore")

X, y, grupos = cargar_datos()
X = X.values
y = y.values
grupos = grupos.values
print("Datos:", X.shape[0], "episodios,", X.shape[1], "variables")


def equilibrar(X_tr, y_tr):
    """Todos los positivos + el mismo número de negativos al azar."""
    azar = np.random.RandomState(42)
    pos = np.where(y_tr == 1)[0]
    neg = np.where(y_tr == 0)[0]
    neg = azar.choice(neg, size=len(pos), replace=False)
    idx = np.concatenate([pos, neg])
    return X_tr[idx], y_tr[idx]


def crear_modelo(nombre):
    if nombre == "Regresion logistica":
        return LogisticRegression(class_weight="balanced", max_iter=1000)
    neuronas = int(nombre.split()[-1])
    return MLPClassifier(hidden_layer_sizes=(neuronas,), activation="logistic",
                         max_iter=200, early_stopping=True, random_state=42)


nombres = ["Regresion logistica", "Perceptron 8", "Perceptron 32", "Perceptron 64"]
metricas = {n: [] for n in nombres}   # sensibilidad de cada partición

# VALIDACIÓN CRUZADA AGRUPADA POR PACIENTE
for k, (i_tr, i_te) in enumerate(GroupKFold(n_splits=5).split(X, y, grupos)):
    print("Partición", k + 1, "de 5 ...")
    escalador = StandardScaler()
    X_tr = escalador.fit_transform(X[i_tr])
    X_te = escalador.transform(X[i_te])
    y_tr, y_te = y[i_tr], y[i_te]
    X_bal, y_bal = equilibrar(X_tr, y_tr)

    for nombre in nombres:
        modelo = crear_modelo(nombre)
        if nombre == "Regresion logistica":
            modelo.fit(X_tr, y_tr)          # usa ponderación de clases
        else:
            modelo.fit(X_bal, y_bal)        # usa datos equilibrados
        prob = modelo.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        metricas[nombre].append(recall_score(y_te, pred))

filas = []
for nombre in nombres:
    v = metricas[nombre]
    fila = {"Modelo": nombre,
            "Sensibilidad (media ± desv.)": "%.3f ± %.3f" % (np.mean(v), np.std(v))}
    for k, valor in enumerate(v):
        fila["Particion " + str(k + 1)] = round(valor, 3)
    filas.append(fila)
tabla = pd.DataFrame(filas)
print("\nSensibilidad en la validación cruzada:")
print(tabla.to_string(index=False))
tabla.to_csv("resultados_validacion_cruzada.csv", index=False)
