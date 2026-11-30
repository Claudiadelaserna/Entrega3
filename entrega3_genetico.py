# Entrega 3 - Algoritmo genético para seleccionar variables
# Ejecutar: python entrega3_genetico.py   (tarda unos minutos)
#
# Cada individuo es una lista de 0/1 (una por variable): 1 = usar la variable.
# Fitness = sensibilidad de una regresión logística en validación
#           - una pequeña penalización por usar muchas variables.

import warnings
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from preparar_datos import cargar_datos

warnings.filterwarnings("ignore")
azar = np.random.RandomState(42)

X, y, grupos = cargar_datos()
nombres_variables = np.array(X.columns)
X = X.values
y = y.values
grupos = grupos.values
n_vars = X.shape[1]

# Test final (20 %) que el algoritmo genético NO ve nunca
i_tr, i_te = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                    random_state=42).split(X, y, grupos))
# Dentro del 80 %: parte para entrenar y parte para validar el fitness
i_a, i_b = next(GroupShuffleSplit(n_splits=1, test_size=0.25,
                                  random_state=1).split(X[i_tr], y[i_tr],
                                                        grupos[i_tr]))
i_a, i_b = i_tr[i_a], i_tr[i_b]
if len(i_a) > 20000:                       # submuestra para ir más rápido
    i_a = azar.choice(i_a, size=20000, replace=False)

escalador = StandardScaler().fit(X[i_a])
X_a, X_b = escalador.transform(X[i_a]), escalador.transform(X[i_b])
y_a, y_b = y[i_a], y[i_b]

# Parámetros del algoritmo genético
TAM_POBLACION = 20
GENERACIONES = 15
PROB_MUTACION = 0.02
PENALIZACION = 0.02    # penaliza usar todas las variables


def fitness(individuo):
    cols = np.where(individuo == 1)[0]
    if len(cols) == 0:
        return 0.0
    modelo = LogisticRegression(class_weight="balanced", max_iter=200)
    modelo.fit(X_a[:, cols], y_a)
    pred = modelo.predict(X_b[:, cols])
    return recall_score(y_b, pred) - PENALIZACION * len(cols) / n_vars


def torneo(poblacion, valores):
    """Elige 2 al azar y devuelve el mejor."""
    i, j = azar.randint(0, len(poblacion), 2)
    return poblacion[i] if valores[i] >= valores[j] else poblacion[j]


# Población inicial aleatoria
poblacion = azar.randint(0, 2, size=(TAM_POBLACION, n_vars))
valores = np.array([fitness(ind) for ind in poblacion])

for gen in range(1, GENERACIONES + 1):
    mejor = poblacion[np.argmax(valores)].copy()     # elitismo: el mejor pasa
    nueva = [mejor]
    while len(nueva) < TAM_POBLACION:
        padre = torneo(poblacion, valores)
        madre = torneo(poblacion, valores)
        corte = azar.randint(1, n_vars)               # cruce de un punto
        hijo = np.concatenate([padre[:corte], madre[corte:]])
        mutar = azar.rand(n_vars) < PROB_MUTACION     # mutación
        hijo[mutar] = 1 - hijo[mutar]
        nueva.append(hijo)
    poblacion = np.array(nueva)
    valores = np.array([fitness(ind) for ind in poblacion])
    print("Generación %2d | mejor fitness %.4f | variables del mejor: %d"
          % (gen, valores.max(), poblacion[np.argmax(valores)].sum()))

mejor = poblacion[np.argmax(valores)]
cols = np.where(mejor == 1)[0]

# ---------------------------------------------------------------
# COMPARACIÓN FINAL EN EL TEST: todas las variables vs seleccionadas
# ---------------------------------------------------------------
esc = StandardScaler().fit(X[i_tr])
X_tr, X_te = esc.transform(X[i_tr]), esc.transform(X[i_te])
y_tr, y_te = y[i_tr], y[i_te]

print("\nResultado en el test (regresión logística):")
for nombre, columnas in [("Todas las variables", np.arange(n_vars)),
                         ("Seleccionadas por el AG", cols)]:
    modelo = LogisticRegression(class_weight="balanced", max_iter=1000)
    modelo.fit(X_tr[:, columnas], y_tr)
    pred = modelo.predict(X_te[:, columnas])
    print("%-24s | variables: %3d | sensibilidad %.3f"
          % (nombre, len(columnas), recall_score(y_te, pred)))

with open("variables_seleccionadas.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(nombres_variables[cols]))
print("\nLas variables elegidas están en variables_seleccionadas.txt")
