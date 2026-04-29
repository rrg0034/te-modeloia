import pickle


RUTA_MODELO = "modelo/clasificador.pkl"


def cargar_modelo():
    with open(RUTA_MODELO, "rb") as archivo:
        return pickle.load(archivo)


def obtener_respuesta(categoria: str) -> str:
    respuestas = {
        "internet": "Revisa si el router esta encendido, comprueba la conexion de red y reinicia el adaptador wifi.",
        "contrasena": "Utiliza la opcion de recuperar contraseña o contacta con soporte para restablecer tus credenciales.",
        "impresora": "Comprueba que la impresora este encendida, conectada y sin atascos de papel.",
        "correo": "Verifica tus credenciales, revisa la conexion a internet y comprueba la configuracion del cliente de correo.",
        "vpn": "Comprueba tu conexion a internet, revisa tus credenciales y vuelve a intentar la conexion VPN.",
        "rendimiento": "Cierra programas en segundo plano, reinicia el equipo y revisa el uso de CPU y memoria."
    }

    return respuestas.get(
        categoria,
        "No se ha encontrado una solucion automatica. Se recomienda escalar la incidencia al soporte tecnico."
    )