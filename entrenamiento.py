import os
import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


RUTA_DATOS = "datos/consultas.csv"
RUTA_MODELO = "modelo/clasificador.pkl"


def entrenar_modelo():
    df = pd.read_csv(RUTA_DATOS)

    X = df["texto"]
    y = df["categoria"]

    pipeline = Pipeline([
        ("vectorizador", TfidfVectorizer()),
        ("clasificador", LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X, y)

    os.makedirs("modelo", exist_ok=True)

    with open(RUTA_MODELO, "wb") as archivo:
        pickle.dump(pipeline, archivo)

    return "Modelo entrenado y guardado correctamente"


if __name__ == "__main__":
    print(entrenar_modelo())