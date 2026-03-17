import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso

datos = {
    "anio": [2025, 2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034, 2035],
    "indice_demanda_ia": [150, 180, 220, 260, 310, 370, 440, 520, 610, 710, 820],
    "crecimiento_centros_datos": [27, 30, 32, 35, 38, 40, 42, 43, 45, 46, 48],
    "demanda_chips": [140, 180, 210, 250, 290, 340, 390, 450, 510, 580, 650],
    "precio_ram": [95, 140, 190, 240, 275, 310, 330, np.nan, np.nan, np.nan, np.nan] 
}

df = pd.DataFrame(datos)

X = df[["anio", "indice_demanda_ia", "crecimiento_centros_datos", "demanda_chips"]]
y = df["precio_ram"]

X_train = X[~y.isna()]
y_train = y[~y.isna()]

modelos = {
    "Regresion Lineal": LinearRegression(),
    "Regresion Ridge": Ridge(alpha=1.0),
    "Regresion Lasso": Lasso(alpha=0.1)
}

predicciones = {}

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    predicciones[nombre] = modelo.predict(X)

plt.figure(figsize=(10,6))

plt.plot(df["anio"], df["precio_ram"], "o", label="Precios reales")

for nombre in modelos.keys():
    plt.plot(df["anio"], predicciones[nombre], label=nombre)

plt.xlabel("Año")
plt.ylabel("Precio RAM (USD)")
plt.title("Proyección del precio de 16GB DDR5 hasta 2035")
plt.xticks(np.arange(2025, 2035, 1))
plt.grid(True)
plt.legend()
plt.show()