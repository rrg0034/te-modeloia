from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from chatbot import cargar_modelo, obtener_respuesta
from entrenamiento import entrenar_modelo
import os


app = FastAPI(title="Asistente IA de Soporte Tecnico")

templates = Jinja2Templates(directory="templates")
modelo = None


class ConsultaEntrada(BaseModel):
    texto: str


@app.on_event("startup")
def iniciar_aplicacion():
    global modelo

    if not os.path.exists("modelo/clasificador.pkl"):
        entrenar_modelo()

    modelo = cargar_modelo()


@app.get("/")
def inicio():
    return {"mensaje": "API del asistente de soporte tecnico funcionando"}


@app.get("/chat")
def mostrar_chat(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.get("/categorias")
def ver_categorias():
    return {
        "categorias": [
            "internet",
            "contrasena",
            "impresora",
            "correo",
            "vpn",
            "rendimiento"
        ]
    }


@app.post("/predecir")
def predecir_consulta(consulta: ConsultaEntrada):
    prediccion = modelo.predict([consulta.texto])[0]
    probabilidades = modelo.predict_proba([consulta.texto])[0]

    confianza = max(probabilidades)

    if confianza < 0.45:
        return {
            "consulta": consulta.texto,
            "categoria_predicha": prediccion,
            "confianza": round(float(confianza), 4),
            "respuesta": "La confianza de la prediccion es baja. Se recomienda derivar esta consulta al soporte tecnico humano."
        }

    respuesta = obtener_respuesta(prediccion)

    return {
        "consulta": consulta.texto,
        "categoria_predicha": prediccion,
        "confianza": round(float(confianza), 4),
        "respuesta": respuesta
    }


@app.post("/reentrenar")
def reentrenar():
    global modelo
    mensaje = entrenar_modelo()
    modelo = cargar_modelo()

    return {"mensaje": mensaje}