"""Postura en 3D de cada persona, para medir desde cualquier lado.

En 2D la flexión de tronco, cuello y brazo sólo se ve de costado: de frente
un trabajador agachado a 60° sale casi derecho. Una cámara de seguridad ve a
la gente de frente, de espaldas y de costado, así que acá cada persona se
mide en 3D:

1. YOLO encuentra a cada persona en el cuadro (su caja).
2. MediaPipe Pose mide sobre el recorte agrandado de esa caja y devuelve los
   33 puntos del cuerpo en metros, en 3D, con el origen en la cadera.
3. Esos puntos se orientan con la gravedad: con la cámara declarada (o
   calibrada) se sabe hacia dónde queda "arriba" en el recorte.
4. Los ángulos se miden en los planos del cuerpo: flexión en el plano
   sagital, inclinación lateral en el frontal, giro entre hombros y cadera, y
   los dos brazos y las dos piernas.

MediaPipe infiere la profundidad de la forma del cuerpo, no la mide: es una
estimación, más ruidosa que un ángulo de costado. Ver el README para lo
medido contra un video de costado.
"""

from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .esqueleto import Angulos

# Índices de MediaPipe Pose (33 puntos).
_INDICES = {
    "nariz": 0, "oreja_izq": 7, "oreja_der": 8,
    "hombro_izq": 11, "hombro_der": 12, "codo_izq": 13, "codo_der": 14,
    "muneca_izq": 15, "muneca_der": 16, "indice_izq": 19, "indice_der": 20,
    "cadera_izq": 23, "cadera_der": 24, "rodilla_izq": 25, "rodilla_der": 26,
    "tobillo_izq": 27, "tobillo_der": 28, "talon_izq": 29, "talon_der": 30,
    "pie_izq": 31, "pie_der": 32,
}

# Modelos oficiales de MediaPipe. "full" es el equilibrio entre velocidad y
# precisión; "heavy" es más preciso y unas tres veces más lento.
_URL_MODELO = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
               "pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task")

# El brazo cuenta como abducido si, visto de frente, se separa del tronco
# más de 30° y va más hacia el costado que hacia adelante. Con 20° y la
# elevación total, el 30 % de los cuadros de gente caminando daba abducido.
ABDUCCION_MINIMA = 30.0

MARGEN_RECORTE = (0.30, 0.15)  # fracción de la caja agregada a los lados y arriba/abajo
LADO_RECORTE = 512


@dataclass
class Cuerpo3D:
    """Una persona medida en 3D."""

    puntos2d: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # píxeles del cuadro
    puntos3d: dict[str, np.ndarray] = field(default_factory=dict)  # metros, ejes de la cámara del recorte
    arriba: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0]))  # gravedad, invertida


def ruta_modelo(nombre: str = "full", carpeta: str | None = None) -> str:
    """Devuelve el archivo .task de MediaPipe, bajándolo la primera vez.

    `nombre` puede ser "lite", "full", "heavy" o la ruta a un .task propio.
    """
    if nombre.endswith(".task"):
        return nombre
    carpeta = Path(carpeta or os.environ.get("ERGONOMIA_MODELOS", Path.home() / ".cache" / "ergonomia"))
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / f"pose_landmarker_{nombre}.task"
    if not destino.exists():
        print(f"Bajando el modelo de pose 3D ({nombre}) a {destino}...")
        temporal = destino.with_suffix(".parcial")
        urllib.request.urlretrieve(_URL_MODELO.format(nombre), temporal)
        temporal.replace(destino)
    return str(destino)


def arriba_en_recorte(camara, cx: float, cy: float, ancho: int, alto: int) -> np.ndarray:
    """La vertical del lugar en los ejes de un recorte centrado en (cx, cy).

    MediaPipe devuelve los puntos 3D como si la cámara mirara derecho al
    recorte. Para una persona en el borde de un gran angular, o con la cámara
    inclinada, "arriba" no es el -y de la imagen: se calcula con el rayo al
    centro del recorte. Ejes como los de la imagen: x a la derecha, y hacia
    abajo, z hacia adelante.
    """
    from .camara import Camara

    camara = camara or Camara()
    x, y, _ = (np.array(v) for v in camara.base())
    z = np.array(camara.rayo(cx, cy, ancho, alto))
    z /= np.linalg.norm(z)
    x = x - np.dot(x, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    vertical = np.array([0.0, 0.0, 1.0])  # en el mundo de la cámara, z es arriba
    return np.array([np.dot(vertical, x), np.dot(vertical, y), np.dot(vertical, z)])


def _unidad(v: np.ndarray) -> np.ndarray | None:
    largo = float(np.linalg.norm(v))
    return None if largo < 1e-9 else v / largo


def _angulo(a: np.ndarray, b: np.ndarray) -> float:
    ua, ub = _unidad(a), _unidad(b)
    if ua is None or ub is None:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(ua, ub), -1.0, 1.0))))


def _flexion(a, vertice, b) -> float:
    """180 menos el ángulo interior en `vertice`: 0 = segmento derecho."""
    return 180.0 - _angulo(a - vertice, b - vertice)


def ejes_del_cuerpo(p: dict[str, np.ndarray], arriba: np.ndarray):
    """(arriba, izquierda, adelante) del cuerpo, ortonormales.

    La izquierda sale de la cadera (más estable que los hombros, que giran con
    los brazos); adelante, de la cara: la nariz queda delante de las orejas.
    """
    u = _unidad(arriba)
    izq = p["cadera_izq"] - p["cadera_der"]
    izq = _unidad(izq - np.dot(izq, u) * u)
    if izq is None:
        return None
    adelante = np.cross(izq, u)
    cara = p["nariz"] - (p["oreja_izq"] + p["oreja_der"]) / 2.0
    cara = cara - np.dot(cara, u) * u
    if np.dot(adelante, cara) < 0:
        # Las convenciones de lado de MediaPipe y de los ejes no siempre
        # coinciden: manda hacia dónde mira la cara.
        adelante = -adelante
        izq = -izq
    return u, izq, adelante


def _brazo(p, s: str, u, izq, adelante, abajo_tronco):
    """Elevación firmada del brazo (positivo = flexión) y si está abducido."""
    brazo = p["codo" + s] - p["hombro" + s]
    elevacion = _angulo(brazo, abajo_tronco)
    hacia_afuera = abs(float(np.dot(brazo, izq)))  # cualquier lado del cuerpo
    hacia_adelante = float(np.dot(brazo, adelante))
    # Separación hacia el costado, vista de frente. Un brazo colgando ya se
    # abre unos 10-20° (el ángulo natural del codo, la ropa, el balanceo al
    # caminar): por eso el umbral, para no sumar abducción a quien camina.
    abajo = _unidad(abajo_tronco)
    hacia_abajo = float(np.dot(brazo, abajo)) if abajo is not None else 0.0
    separacion = math.degrees(math.atan2(hacia_afuera, hacia_abajo))
    abducido = separacion > ABDUCCION_MINIMA and hacia_afuera > abs(hacia_adelante)
    if hacia_adelante < 0 and not abducido:
        return -elevacion, False  # extensión: hacia atrás
    return elevacion, abducido


def calcular_angulos_3d(c: Cuerpo3D) -> Angulos | None:
    """Ángulos REBA en 3D. Del brazo y la pierna se informa el lado peor."""
    p = c.puntos3d
    if not p:
        return None
    ejes = ejes_del_cuerpo(p, c.arriba)
    if ejes is None:
        return None
    u, izq, adelante = ejes
    cadera = (p["cadera_izq"] + p["cadera_der"]) / 2.0
    hombros = (p["hombro_izq"] + p["hombro_der"]) / 2.0
    tronco = hombros - cadera
    largo = float(np.linalg.norm(tronco))
    if largo < 1e-6:
        return None

    a = Angulos(metodo="3d")
    a.tronco = math.degrees(math.atan2(float(np.dot(tronco, adelante)), float(np.dot(tronco, u))))
    a.tronco_lateral = math.degrees(math.atan2(float(np.dot(tronco, izq)), float(np.dot(tronco, u))))
    # Giro: hombros contra cadera, vistos desde arriba.
    linea_hombros = p["hombro_izq"] - p["hombro_der"]
    linea_hombros = linea_hombros - np.dot(linea_hombros, u) * u
    # Se compara la recta, no el sentido: si MediaPipe cambió izquierda por
    # derecha, la línea de hombros apunta al revés y daría 180° en vez de 0°.
    giro = _angulo(linea_hombros, izq)
    a.tronco_giro = min(giro, 180.0 - giro)

    cabeza = (p["oreja_izq"] + p["oreja_der"]) / 2.0
    cuello = cabeza - hombros
    eje_t = tronco / largo
    # Flexión del cuello respecto del tronco, en el plano sagital del cuerpo.
    adelante_t = _unidad(adelante - np.dot(adelante, eje_t) * eje_t)
    if adelante_t is not None:
        a.cuello = math.degrees(math.atan2(float(np.dot(cuello, adelante_t)), float(np.dot(cuello, eje_t))))

    peor = None
    for s in ("_izq", "_der"):
        elevacion, abducido = _brazo(p, s, u, izq, adelante, -tronco)
        antebrazo = _flexion(p["hombro" + s], p["codo" + s], p["muneca" + s])
        muneca = _flexion(p["codo" + s], p["muneca" + s], p["indice" + s])
        clave = (abs(elevacion), antebrazo)
        if peor is None or clave > peor[0]:
            peor = (clave, s, elevacion, abducido, antebrazo, muneca)
    _, lado, a.brazo, a.brazo_abducido, a.antebrazo, a.muneca = peor
    a.lado = "izq" if lado == "_izq" else "der"

    rodillas = [_flexion(p["cadera" + s], p["rodilla" + s], p["tobillo" + s]) for s in ("_izq", "_der")]
    a.rodilla = max(rodillas)
    muslos = [p["rodilla" + s] - p["cadera" + s] for s in ("_izq", "_der")]
    a.sentado = all(abs(float(np.dot(m, u))) < float(np.linalg.norm(m - np.dot(m, u) * u)) for m in muslos)

    tobillo = min((p["tobillo_izq"], p["tobillo_der"]), key=lambda t: float(np.dot(t, u)))
    muneca_baja = min((p["muneca_izq"], p["muneca_der"]), key=lambda m: float(np.dot(m, u)))
    a.altura_muneca = float(np.dot(muneca_baja - cadera, u)) / largo
    a.muneca_sobre_piso = float(np.dot(muneca_baja - tobillo, u)) / largo
    return a


class Pose3D:
    """MediaPipe Pose sobre el recorte de cada persona."""

    def __init__(self, modelo: str = "full"):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        opciones = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ruta_modelo(modelo)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
        )
        self.detector = vision.PoseLandmarker.create_from_options(opciones)

    def cerrar(self) -> None:
        self.detector.close()

    def medir(self, cuadro_bgr: np.ndarray, caja, camara=None) -> Cuerpo3D | None:
        import cv2
        import mediapipe as mp

        alto, ancho = cuadro_bgr.shape[:2]
        x1, y1, x2, y2 = caja
        mx, my = (x2 - x1) * MARGEN_RECORTE[0], (y2 - y1) * MARGEN_RECORTE[1]
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(ancho, int(x2 + mx)), min(alto, int(y2 + my))
        if x2 - x1 < 8 or y2 - y1 < 16:
            return None
        recorte = cuadro_bgr[y1:y2, x1:x2]
        escala = LADO_RECORTE / max(recorte.shape[:2])
        recorte = cv2.resize(recorte, None, fx=escala, fy=escala,
                             interpolation=cv2.INTER_CUBIC if escala > 1 else cv2.INTER_AREA)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB))
        resultado = self.detector.detect(imagen)
        if not resultado.pose_landmarks or not resultado.pose_world_landmarks:
            return None
        h, w = recorte.shape[:2]
        en_imagen, en_mundo = resultado.pose_landmarks[0], resultado.pose_world_landmarks[0]
        puntos2d = {n: (x1 + en_imagen[i].x * w / escala, y1 + en_imagen[i].y * h / escala,
                        float(en_imagen[i].visibility or 0.0)) for n, i in _INDICES.items()}
        puntos3d = {n: np.array([en_mundo[i].x, en_mundo[i].y, en_mundo[i].z]) for n, i in _INDICES.items()}
        arriba = arriba_en_recorte(camara, (x1 + x2) / 2.0, (y1 + y2) / 2.0, ancho, alto)
        return Cuerpo3D(puntos2d, puntos3d, arriba)
