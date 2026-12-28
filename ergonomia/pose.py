"""Modelos de estimación de pose: de un cuadro BGR a un Esqueleto.

Dos opciones, las dos corren local (el video no sale de la máquina):

- "yolo": Ultralytics YOLO-pose (17 puntos COCO). Baja los pesos solo la
  primera vez. No trae los dedos, así que la muñeca no se mide.
- "mediapipe": MediaPipe Pose Landmarker (33 puntos, incluye dedos índice).
  Necesita el archivo .task descargado aparte (ver README).
- "grabada": no infiere nada, relee keypoints guardados. Es como entra lo que
  mide la IMX500 dentro del sensor (ver ergonomia.capturar_imx500).

Si en el cuadro hay varias personas, `estimar` toma la más grande: se supone
que la cámara apunta al trabajador del puesto evaluado. Para cámaras de
seguridad, que ven a varias personas, `estimar_todos` las devuelve a todas y
`ergonomia.seleccion.Seguidor` elige al trabajador de la zona del puesto.
"""

from __future__ import annotations

import numpy as np

from .esqueleto import Esqueleto

_COCO = (
    "nariz", None, None, "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der",
    "muneca_izq", "muneca_der", "cadera_izq", "cadera_der",
    "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der",
)

_MEDIAPIPE = {
    0: "nariz", 7: "oreja_izq", 8: "oreja_der",
    11: "hombro_izq", 12: "hombro_der", 13: "codo_izq", 14: "codo_der",
    15: "muneca_izq", 16: "muneca_der", 19: "indice_izq", 20: "indice_der",
    23: "cadera_izq", 24: "cadera_der", 25: "rodilla_izq", 26: "rodilla_der",
    27: "tobillo_izq", 28: "tobillo_der",
}


class PoseYolo:
    # Lado del recorte agrandado: el tamaño de entrada por defecto del modelo.
    LADO_RECORTE = 640
    MARGEN_RECORTE = 0.25  # fracción de la caja que se agrega alrededor

    def __init__(self, pesos: str = "yolo11n-pose.pt", entrada: int = 640):
        from ultralytics import YOLO

        self.modelo = YOLO(pesos)
        # Lado al que se achica el cuadro antes de entrar al modelo. En una
        # cámara de seguridad las personas son chicas y con 640 el modelo no
        # las ve: en el video de vigilancia de OpenCV (768x576, personas de
        # unos 100 px) detectó 16 de unas 120; con 1280, 113.
        self.entrada = entrada

    def cerrar(self) -> None:
        pass

    @staticmethod
    def _esqueletos(resultado, dx: float = 0.0, dy: float = 0.0, escala: float = 1.0) -> list[Esqueleto]:
        if resultado.keypoints is None or len(resultado.boxes) == 0:
            return []
        cajas = resultado.boxes.xyxy.cpu().numpy()
        todos = resultado.keypoints.xy.cpu().numpy()
        confs = resultado.keypoints.conf
        confs = confs.cpu().numpy() if confs is not None else np.ones(todos.shape[:2])
        salida = []
        for caja, xy, conf in zip(cajas, todos, confs):
            puntos = {nombre: (float(xy[j][0]) / escala + dx, float(xy[j][1]) / escala + dy, float(conf[j]))
                      for j, nombre in enumerate(_COCO) if nombre}
            x1, y1, x2, y2 = (float(v) for v in caja)
            salida.append(Esqueleto(puntos, caja=(x1 / escala + dx, y1 / escala + dy,
                                                  x2 / escala + dx, y2 / escala + dy)))
        return salida

    def estimar_todos(self, cuadro_bgr: np.ndarray, tiempo_ms: int) -> list[Esqueleto]:
        return self._esqueletos(self.modelo(cuadro_bgr, imgsz=self.entrada, verbose=False)[0])

    def estimar(self, cuadro_bgr: np.ndarray, tiempo_ms: int) -> Esqueleto | None:
        todos = self.estimar_todos(cuadro_bgr, tiempo_ms)
        if not todos:
            return None
        return max(todos, key=lambda e: (e.caja[2] - e.caja[0]) * (e.caja[3] - e.caja[1]))

    def refinar(self, cuadro_bgr: np.ndarray, caja, tiempo_ms: int) -> Esqueleto | None:
        """Vuelve a medir a una persona chica sobre un recorte agrandado.

        El modelo ve el cuadro entero achicado a 640 px: una persona de 150 px
        en un cuadro de 1080 le llega con 90 px. Recortándola con margen y
        agrandando el recorte a 640, le llega con más de 400. No agrega
        información que la cámara no tenía, pero el modelo localiza mejor los
        puntos, sobre todo muñecas y tobillos.
        """
        import cv2

        alto, ancho = cuadro_bgr.shape[:2]
        x1, y1, x2, y2 = caja
        mx, my = (x2 - x1) * self.MARGEN_RECORTE, (y2 - y1) * self.MARGEN_RECORTE
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(ancho, int(x2 + mx)), min(alto, int(y2 + my))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        recorte = cuadro_bgr[y1:y2, x1:x2]
        escala = self.LADO_RECORTE / max(recorte.shape[:2])
        if escala <= 1.0:
            return None
        recorte = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
        todos = self._esqueletos(self.modelo(recorte, verbose=False)[0], x1, y1, escala)
        if not todos:
            return None
        # En el recorte puede asomar otra persona: se toma la más grande, que
        # es la que se recortó.
        return max(todos, key=lambda e: (e.caja[2] - e.caja[0]) * (e.caja[3] - e.caja[1]))


class PoseMediaPipe:
    def __init__(self, modelo_task: str, personas: int = 1):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        opciones = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=modelo_task),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=personas,
        )
        self.detector = vision.PoseLandmarker.create_from_options(opciones)

    def cerrar(self) -> None:
        # Cerrarlo a mano: si queda para el recolector al salir de Python,
        # MediaPipe tira un error (inofensivo pero confuso) porque sus
        # librerías ya se descargaron.
        self.detector.close()

    def estimar_todos(self, cuadro_bgr: np.ndarray, tiempo_ms: int) -> list[Esqueleto]:
        import cv2
        import mediapipe as mp

        alto, ancho = cuadro_bgr.shape[:2]
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(cuadro_bgr, cv2.COLOR_BGR2RGB))
        resultado = self.detector.detect_for_video(imagen, tiempo_ms)
        salida = []
        for puntos in resultado.pose_landmarks or []:
            salida.append(Esqueleto({nombre: (puntos[j].x * ancho, puntos[j].y * alto,
                                              float(puntos[j].visibility or 0.0))
                                     for j, nombre in _MEDIAPIPE.items()}))
        return salida

    def estimar(self, cuadro_bgr: np.ndarray, tiempo_ms: int) -> Esqueleto | None:
        todos = self.estimar_todos(cuadro_bgr, tiempo_ms)
        return todos[0] if todos else None


class PoseGrabada:
    """Relee keypoints ya grabados, en vez de correr un modelo.

    Sirve para dos cosas: comparar contra lo que largó la IMX500 (que sólo se
    puede medir en vivo, con la cámara puesta) y repetir una corrida sin
    volver a inferir. El archivo lo deja `ergonomia.capturar_imx500`: una línea
    por cuadro, con el número de cuadro y los 17 puntos COCO.

    Se busca por número de cuadro y no por orden de llamada, así sigue
    funcionando si quien lo usa saltea cuadros.
    """

    def __init__(self, ruta_jsonl: str):
        import json

        self.por_cuadro: dict[int, list[list[float]] | None] = {}
        with open(ruta_jsonl, "r", encoding="utf-8") as archivo:
            for numero, linea in enumerate(archivo, start=1):
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    fila = json.loads(linea)
                except json.JSONDecodeError:
                    continue  # una línea rota no tira abajo la comparación
                self.por_cuadro[int(fila["cuadro"])] = fila.get("puntos")
        if not self.por_cuadro:
            raise SystemExit(f"Sin keypoints utilizables en {ruta_jsonl}")

    def cerrar(self) -> None:
        pass

    def estimar(self, cuadro_bgr: np.ndarray, tiempo_ms: int) -> Esqueleto | None:
        # `tiempo_ms` viene como el número de cuadro por cien (ver comparar.py).
        puntos = self.por_cuadro.get(tiempo_ms // 100)
        if not puntos:
            return None
        return Esqueleto({nombre: (float(p[0]), float(p[1]), float(p[2]))
                          for nombre, p in zip(_COCO, puntos) if nombre})


def crear_modelo(nombre: str, ruta_modelo: str | None, personas: int = 1, entrada: int = 640):
    """`personas` > 1 hace que MediaPipe busque a varias (YOLO siempre las ve a todas).

    `entrada` es el lado al que YOLO achica el cuadro (ver PoseYolo).
    """
    if nombre == "yolo":
        return PoseYolo(ruta_modelo or "yolo11n-pose.pt", entrada)
    if nombre == "mediapipe":
        if not ruta_modelo:
            raise SystemExit("MediaPipe necesita --ruta-modelo con el archivo pose_landmarker_*.task (ver README).")
        return PoseMediaPipe(ruta_modelo, personas)
    if nombre == "grabada":
        if not ruta_modelo:
            raise SystemExit("Hace falta el keypoints.jsonl que deja ergonomia.capturar_imx500.")
        return PoseGrabada(ruta_modelo)
    raise SystemExit(f"Modelo de pose desconocido: {nombre}")
