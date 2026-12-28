"""Analiza a TODAS las personas que ve una cámara de seguridad, en 3D.

Uso (desde la raíz del repo):

    python -m ergonomia.personas video.mp4 --camara-inclinacion 25 --camara-fov 100 --video-superpuesto

A diferencia de `ergonomia.analizar`, que mide a un trabajador filmado de
costado, acá:

- se detecta y se sigue a cada persona del cuadro, cada una con su número;
- cada persona se mide en 3D (ver `ergonomia.pose3d`), así que sirve de
  frente, de espaldas o de costado;
- el informe tiene una tabla con todas las personas y el detalle de las que
  estuvieron a la vista el tiempo suficiente;
- los videos muestran el cuerpo completo de cada una: el tronco como un
  cuadrilátero entre hombros y caderas, los dos brazos, las dos piernas y la
  cabeza, del color de su nivel de riesgo REBA.

Deja en la carpeta de salida informe.pdf, informe.md, informe.json y
personas.csv (ángulos de cada persona en cada cuadro), y los videos que se
pidan. --video-superpuesto muestra a las personas: usarlo sólo con su
consentimiento; --video-esqueleto muestra sólo los cuerpos dibujados.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np

from . import camara as camara_fija
from .analizar import _a_h264, _abrir_video
from .esqueleto import Angulos, Esqueleto
from .informe import SEGUNDOS_MEDIDOS_MINIMOS, Cuadro, armar_informe, informe_markdown
from .pdf import guardar_pdf
from .pose import PoseYolo
from .pose3d import Pose3D, calcular_angulos_3d
from .reba import AGARRES, NIVELES, Condiciones, calcular_reba
from .seleccion import pies, zona_desde_texto

# Por debajo de este alto (píxeles de la caja) la persona se sigue y se
# dibuja, pero no se mide: el modelo 3D inventa los brazos y las piernas.
ALTO_MINIMO_PX = 60
# La muñeca sale de tres puntos muy juntos (codo, muñeca y nudillo): en una
# persona de menos de este alto, la mano ocupa unos pocos píxeles y el desvío
# medido es ruido (daba más de 15° en el 80 % de la gente caminando). Ahí la
# muñeca no se mide y el REBA la toma como neutra, como en el informe 2D.
ALTO_MUNECA_PX = 200
# Ventana de la mediana móvil sobre los ángulos de cada persona. A 5 cuadros
# por segundo son 1,2 s: borra los saltos de un cuadro sin aplanar un
# agacharse, que dura más.
VENTANA_SUAVIZADO = 5
# Seguimiento: dos cajas son la misma persona si se superponen al menos esto
# (intersección sobre unión), o si el centro se movió menos de media altura.
IOU_MINIMO = 0.25
# Caminar: los pies se mueven más que esta fracción del alto de la persona por
# segundo, medido en una ventana de VENTANA_CAMINAR_S. Caminando a paso normal
# (1,3 m/s) son unas 0,75 alturas por segundo de costado, pero acercándose o
# alejándose de la cámara baja a 0,15-0,3: en el video de vigilancia la mediana
# de los peatones daba 0,15-0,55. Trabajando en el lugar, los pies casi no se
# mueven: levantando cajas, el percentil 90 daba 0,12-0,16 aun midiendo con la
# caja de la persona, que se corre al estirar los brazos; con los tobillos, menos.
VELOCIDAD_CAMINAR = 0.15
VENTANA_CAMINAR_S = 1.0
# Detecciones repetidas: al agacharse, YOLO a veces da dos cajas para la misma
# persona (una sin las piernas). Son la misma si sus puntos visibles en común
# quedan, en la mediana, a menos de esta fracción del alto de la persona. En
# el video de levantamiento de cajas las repetidas daban 3-6 %; dos personas
# distintas, aun pegadas, tienen la cabeza, los hombros y la cadera en otro
# lugar.
REPETIDA_DISTANCIA = 0.10
REPETIDA_PUNTOS_MINIMOS = 4
REPETIDA_CONFIANZA = 0.5
# Una persona que no aparece por más de esto se da por ida.
SEGUNDOS_PERDIDA = 2.0
# Cuántas personas se detallan en el informe (las de mayor riesgo).
INFORMES_MAXIMOS = 8

_COLOR_NIVEL = {
    "inapreciable": (120, 220, 120), "bajo": (120, 220, 120), "medio": (0, 210, 255),
    "alto": (60, 60, 255), "muy alto": (60, 60, 255),
}
_SIN_MEDIR = (170, 170, 170)

_EXTREMIDADES = (
    ("hombro_izq", "codo_izq"), ("codo_izq", "muneca_izq"),
    ("hombro_der", "codo_der"), ("codo_der", "muneca_der"),
    ("cadera_izq", "rodilla_izq"), ("rodilla_izq", "tobillo_izq"), ("tobillo_izq", "pie_izq"),
    ("cadera_der", "rodilla_der"), ("rodilla_der", "tobillo_der"), ("tobillo_der", "pie_der"),
)


# --- seguimiento -------------------------------------------------------------

def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _misma_persona(a: Esqueleto, b: Esqueleto) -> bool:
    alto = max(a.caja[3] - a.caja[1], b.caja[3] - b.caja[1], 1.0)
    distancias = [np.hypot(pa[0] - pb[0], pa[1] - pb[1])
                  for nombre, pa in a.puntos.items()
                  if (pb := b.puntos.get(nombre)) is not None
                  and pa[2] >= REPETIDA_CONFIANZA and pb[2] >= REPETIDA_CONFIANZA]
    if len(distancias) < REPETIDA_PUNTOS_MINIMOS:
        return False
    return float(np.median(distancias)) < REPETIDA_DISTANCIA * alto


def quitar_repetidas(esqueletos: list[Esqueleto]) -> list[Esqueleto]:
    """Deja una sola detección por persona.

    De cada grupo repetido queda la que tiene más puntos visibles, con la caja
    que abarca a todas: así el recorte 3D incluye las piernas aunque la mejor
    detección las haya dejado afuera.
    """
    def visibles(e: Esqueleto) -> int:
        return sum(1 for p in e.puntos.values() if p[2] >= REPETIDA_CONFIANZA)

    quedan: list[Esqueleto] = []
    for e in sorted(esqueletos, key=visibles, reverse=True):
        for i, otra in enumerate(quedan):
            if _misma_persona(e, otra):
                quedan[i] = replace(otra, caja=(min(otra.caja[0], e.caja[0]), min(otra.caja[1], e.caja[1]),
                                                max(otra.caja[2], e.caja[2]), max(otra.caja[3], e.caja[3])))
                break
        else:
            quedan.append(e)
    return quedan


class Rastreador:
    """Le pone a cada caja el número de la persona que ya venía en ese lugar.

    Se asigna de a pares, empezando por los que más se superponen: con pocas
    personas por cuadro alcanza y no depende de librerías externas.
    """

    def __init__(self, cuadros_perdida: int):
        self.cuadros_perdida = cuadros_perdida
        self.pistas: dict[int, tuple[tuple, int]] = {}  # número -> (última caja, cuadro)
        self.siguiente = 1

    def asignar(self, cajas: list[tuple], cuadro: int) -> list[int]:
        self.pistas = {n: (c, k) for n, (c, k) in self.pistas.items() if cuadro - k <= self.cuadros_perdida}
        pares = []
        for i, caja in enumerate(cajas):
            alto = caja[3] - caja[1]
            cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
            for n, (vieja, _) in self.pistas.items():
                iou = _iou(caja, vieja)
                distancia = np.hypot(cx - (vieja[0] + vieja[2]) / 2, cy - (vieja[1] + vieja[3]) / 2)
                if iou >= IOU_MINIMO or distancia < 0.5 * alto:
                    pares.append((iou - distancia / max(alto, 1.0), i, n))
        numeros: list[int | None] = [None] * len(cajas)
        usados = set()
        for _, i, n in sorted(pares, reverse=True):
            if numeros[i] is None and n not in usados:
                numeros[i] = n
                usados.add(n)
        for i, caja in enumerate(cajas):
            if numeros[i] is None:
                numeros[i] = self.siguiente
                self.siguiente += 1
            self.pistas[numeros[i]] = (caja, cuadro)
        return numeros  # type: ignore[return-value]


# --- medición ----------------------------------------------------------------

@dataclass
class Observacion:
    """Una persona en un cuadro."""

    indice: int  # número de cuadro analizado (no del video)
    caja: tuple[float, float, float, float]
    puntos2d: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    angulos: Angulos | None = None
    centro: tuple[float, float] | None = None
    piso: tuple[float, float] | None = None
    vista_cenital: bool = False
    pies: tuple[float, float] | None = None  # tobillos en píxeles (o el borde de abajo de la caja)
    caminando: bool = False


_CAMPOS_NUMERICOS = ("tronco", "cuello", "brazo", "antebrazo", "muneca", "rodilla", "altura_muneca",
                     "muneca_sobre_piso", "tronco_lateral", "tronco_giro")
_CAMPOS_SI_NO = ("brazo_abducido", "sentado")


def suavizar(angulos: list[Angulos | None], ventana: int = VENTANA_SUAVIZADO) -> list[Angulos | None]:
    """Mediana móvil de cada ángulo, entre cuadros medidos de la misma persona.

    La estimación 3D salta unos grados de un cuadro a otro aunque la persona
    esté quieta, y en personas chicas algún cuadro sale muy mal. La mediana
    borra esos cuadros sueltos sin correr los cambios reales de postura.
    """
    medidos = [i for i, a in enumerate(angulos) if a is not None]
    salida = list(angulos)
    medio = ventana // 2
    for k, i in enumerate(medidos):
        vecinos = [angulos[j] for j in medidos[max(0, k - medio):k + medio + 1]]
        cambios = {}
        for campo in _CAMPOS_NUMERICOS:
            valores = [getattr(a, campo) for a in vecinos if getattr(a, campo) is not None]
            if valores and getattr(angulos[i], campo) is not None:
                cambios[campo] = float(np.median(valores))
        for campo in _CAMPOS_SI_NO:
            valores = [getattr(a, campo) for a in vecinos if getattr(a, campo) is not None]
            if valores and getattr(angulos[i], campo) is not None:
                cambios[campo] = sum(valores) * 2 > len(valores)
        salida[i] = replace(angulos[i], **cambios)
    return salida


def analizar_personas(ruta: str, detector, pose3d, camara=None, cuadros_por_segundo: float = 5.0,
                      zona=None, alto_minimo: int = ALTO_MINIMO_PX):
    """Primera pasada: detecta, sigue y mide. Devuelve (personas, tiempos, fps, tamaño).

    `personas` es número -> lista de Observacion, ya suavizadas.
    """
    from .camara import DEPRESION_MAXIMA

    captura, convertido = _abrir_video(ruta)
    fps_video = captura.get(cv2.CAP_PROP_FPS) or 30.0
    paso = max(1, int(round(fps_video / cuadros_por_segundo)))
    fps = fps_video / paso
    rastreador = Rastreador(int(SEGUNDOS_PERDIDA * fps))
    personas: dict[int, list[Observacion]] = {}
    tiempos: list[float] = []
    tamano = (0, 0)
    indice_video = 0
    while True:
        ok, imagen = captura.read()
        if not ok:
            break
        if indice_video % paso:
            indice_video += 1
            continue
        alto, ancho = imagen.shape[:2]
        tamano = (ancho, alto)
        if camara is not None and camara.verticales:
            camara = camara.calibrada(ancho, alto)
        k = len(tiempos)
        tiempos.append(indice_video / fps_video)
        esqueletos = quitar_repetidas([e for e in detector.estimar_todos(imagen, int(tiempos[-1] * 1000))
                                       if e.caja is not None])
        if zona is not None:
            esqueletos = [e for e in esqueletos
                          if (p := pies(e)) is not None and zona.contiene(p[0] / ancho, p[1] / alto)]
        numeros = rastreador.asignar([e.caja for e in esqueletos], k)
        for numero, e in zip(numeros, esqueletos):
            obs = Observacion(k, e.caja)
            p = pies(e)
            obs.pies = (float(p[0]), float(p[1])) if p is not None else ((e.caja[0] + e.caja[2]) / 2, e.caja[3])
            x1, y1, x2, y2 = e.caja
            obs.centro = ((x1 + x2) / 2 / ancho, (y1 + y2) / 2 / alto)
            if camara is not None:
                obs.piso = camara.posicion_en_piso(e, ancho, alto)
                cadera = e.punto("cadera_izq") or e.punto("cadera_der") or ((x1 + x2) / 2, (y1 + y2) / 2)
                obs.vista_cenital = camara.depresion(cadera[0], cadera[1], ancho, alto) > DEPRESION_MAXIMA
            if y2 - y1 >= alto_minimo and not obs.vista_cenital:
                cuerpo = pose3d.medir(imagen, e.caja, camara)
                if cuerpo is not None:
                    obs.puntos2d = cuerpo.puntos2d
                    obs.angulos = calcular_angulos_3d(cuerpo)
                    if obs.angulos is not None and y2 - y1 < ALTO_MUNECA_PX:
                        obs.angulos.muneca = None
            if not obs.puntos2d:
                # Sin 3D, se dibuja lo que vio YOLO.
                obs.puntos2d = dict(e.puntos)
            personas.setdefault(numero, []).append(obs)
        indice_video += 1
    captura.release()
    if convertido is not None:
        convertido.unlink(missing_ok=True)
    for lista in personas.values():
        for obs, a in zip(lista, suavizar([o.angulos for o in lista])):
            obs.angulos = a
        marcar_caminando(lista, fps)
    return personas, tiempos, fps, tamano


def marcar_caminando(lista: list[Observacion], fps: float) -> None:
    """Marca los cuadros en que la persona se traslada.

    Al caminar los brazos se balancean: sin esta marca, cada paso contaba como
    un movimiento repetitivo y el REBA de cualquiera que pasaba sumaba +1 por
    actividad. La velocidad es la de los pies, relativa al alto de la persona
    parada (el percentil 90 de su caja, para que agacharse no la achique).
    """
    if not lista or fps <= 0:
        return
    altos = [o.caja[3] - o.caja[1] for o in lista]
    alto = max(float(np.percentile(altos, 90)), 1.0)
    medio = max(1, int(round(VENTANA_CAMINAR_S * fps / 2)))
    for i, obs in enumerate(lista):
        vecinos = [o for o in lista[max(0, i - medio):i + medio + 1]
                   if abs(o.indice - obs.indice) <= medio and o.pies is not None]
        if len(vecinos) < 2:
            continue
        primero, ultimo = vecinos[0], vecinos[-1]
        segundos = (ultimo.indice - primero.indice) / fps
        if segundos <= 0:
            continue
        distancia = np.hypot(ultimo.pies[0] - primero.pies[0], ultimo.pies[1] - primero.pies[1])
        obs.caminando = distancia / alto / segundos > VELOCIDAD_CAMINAR


def cuadros_de(lista: list[Observacion], tiempos: list[float], alto_minimo_px: bool = True) -> list[Cuadro]:
    """La serie de una persona, desde que aparece hasta que se va (None cuando no se la ve)."""
    por_indice = {o.indice: o for o in lista}
    salida = []
    for k in range(lista[0].indice, lista[-1].indice + 1):
        o = por_indice.get(k)
        if o is None:
            salida.append(Cuadro(tiempos[k], None))
            continue
        # Vista pero sin medir (chica, tapada o desde arriba): cuenta como
        # cuerpo no medible, no como "sin persona".
        medida = o.angulos is not None
        salida.append(Cuadro(tiempos[k], o.angulos, o.centro, medida or o.vista_cenital, o.piso, o.vista_cenital,
                             o.caminando))
    return salida


# --- dibujo ------------------------------------------------------------------

def _p(puntos, nombre, minimo=0.0):
    q = puntos.get(nombre)
    if q is None or q[2] < minimo:
        return None
    return int(round(q[0])), int(round(q[1]))


def dibujar_persona(lienzo: np.ndarray, obs: Observacion, numero: int, reba) -> None:
    """Cuerpo completo: tronco relleno, brazos, piernas, cuello y cabeza."""
    color = _COLOR_NIVEL[reba.nivel] if reba is not None else _SIN_MEDIR
    p = obs.puntos2d
    alto_caja = obs.caja[3] - obs.caja[1]
    grosor = max(1, int(round(alto_caja / 60)))
    # Con 3D se dibujan todos los puntos (MediaPipe ubica también los tapados);
    # con sólo YOLO, los que vio.
    minimo = 0.0 if obs.angulos is not None else 0.3

    tronco = [_p(p, n, minimo) for n in ("hombro_izq", "hombro_der", "cadera_der", "cadera_izq")]
    if all(tronco):
        poligono = np.array(tronco, dtype=np.int32)
        capa = lienzo.copy()
        cv2.fillPoly(capa, [poligono], color)
        cv2.addWeighted(capa, 0.35, lienzo, 0.65, 0, dst=lienzo)
        cv2.polylines(lienzo, [poligono], True, color, grosor + 1, cv2.LINE_AA)
    for a, b in _EXTREMIDADES:
        pa, pb = _p(p, a, minimo), _p(p, b, minimo)
        if pa and pb:
            cv2.line(lienzo, pa, pb, color, grosor + 1, cv2.LINE_AA)
    for nombre in ("codo_izq", "codo_der", "muneca_izq", "muneca_der", "rodilla_izq", "rodilla_der",
                   "tobillo_izq", "tobillo_der"):
        q = _p(p, nombre, minimo)
        if q:
            cv2.circle(lienzo, q, grosor + 1, (255, 255, 255), -1, cv2.LINE_AA)
    orejas = [q for q in (_p(p, "oreja_izq", minimo), _p(p, "oreja_der", minimo)) if q]
    nariz = _p(p, "nariz", minimo)
    hombros = [q for q in (_p(p, "hombro_izq", minimo), _p(p, "hombro_der", minimo)) if q]
    if orejas or nariz:
        cabeza_pts = orejas + ([nariz] if nariz else [])
        cabeza = (int(np.mean([q[0] for q in cabeza_pts])), int(np.mean([q[1] for q in cabeza_pts])))
        radio = max(3, int(alto_caja * 0.06))
        cv2.circle(lienzo, cabeza, radio, color, grosor + 1, cv2.LINE_AA)
        if hombros:
            cuello = (int(np.mean([q[0] for q in hombros])), int(np.mean([q[1] for q in hombros])))
            cv2.line(lienzo, cuello, cabeza, color, grosor + 1, cv2.LINE_AA)

    texto = f"#{numero}" + (f" REBA {reba.puntaje}" if reba is not None else "")
    if obs.angulos is not None and obs.angulos.tronco is not None:
        texto += f"  tronco {obs.angulos.tronco:.0f}"
    escala = max(0.35, min(0.7, alto_caja / 220))
    (w, h), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    x = max(2, min(int(obs.caja[0]), lienzo.shape[1] - w - 4))
    y = max(h + 4, int(obs.caja[1]) - 4)
    cv2.rectangle(lienzo, (x - 2, y - h - 4), (x + w + 2, y + 3), (0, 0, 0), -1)
    cv2.putText(lienzo, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 1, cv2.LINE_AA)


def guardar_videos(ruta: str, personas, tiempos, fps, condiciones: Condiciones,
                   superpuesto: str | None, esqueleto: str | None) -> None:
    """Segunda pasada sobre el video: dibuja a cada persona con sus ángulos ya suavizados."""
    salidas = [s for s in (superpuesto, esqueleto) if s]
    if not salidas:
        return
    por_cuadro: dict[int, list[tuple[int, Observacion]]] = {}
    for numero, lista in personas.items():
        for o in lista:
            por_cuadro.setdefault(o.indice, []).append((numero, o))
    captura, convertido = _abrir_video(ruta)
    fps_video = captura.get(cv2.CAP_PROP_FPS) or 30.0
    paso = max(1, int(round(fps_video / fps)))
    escritores: dict[str, cv2.VideoWriter] = {}
    indice_video, k = 0, 0
    while k < len(tiempos):
        ok, imagen = captura.read()
        if not ok:
            break
        if indice_video % paso:
            indice_video += 1
            continue
        alto, ancho = imagen.shape[:2]
        presentes = por_cuadro.get(k, [])
        rebas = {n: (calcular_reba(o.angulos, condiciones) if o.angulos else None) for n, o in presentes}
        medidas = [r for r in rebas.values() if r is not None]
        for salida in salidas:
            if salida not in escritores:
                escritores[salida] = cv2.VideoWriter(salida, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ancho, alto))
            lienzo = imagen.copy() if salida == superpuesto else np.zeros_like(imagen)
            for numero, o in presentes:
                dibujar_persona(lienzo, o, numero, rebas[numero])
            texto = f"{tiempos[k]:.1f} s   {len(presentes)} personas, {len(medidas)} medidas"
            if medidas:
                peor = max(medidas, key=lambda r: r.puntaje)
                texto += f"   REBA max {peor.puntaje} ({peor.nivel})"
            escala = max(0.45, ancho / 1400)
            cv2.rectangle(lienzo, (0, 0), (ancho, int(30 * escala / 0.55)), (0, 0, 0), -1)
            cv2.putText(lienzo, texto, (8, int(22 * escala / 0.55)), cv2.FONT_HERSHEY_SIMPLEX, escala,
                        (255, 255, 255), 1, cv2.LINE_AA)
            escritores[salida].write(lienzo)
        indice_video += 1
        k += 1
    captura.release()
    if convertido is not None:
        convertido.unlink(missing_ok=True)
    for salida, escritor in escritores.items():
        escritor.release()
        _a_h264(Path(salida))


# --- informe -----------------------------------------------------------------

def _bajar_titulos(texto: str, niveles: int = 2) -> str:
    salida = []
    for linea in texto.splitlines():
        if linea.startswith("#"):
            linea = "#" * niveles + linea
        salida.append(linea)
    return "\n".join(salida)


def informe_personas(personas, tiempos, fps, condiciones: Condiciones, datos: dict,
                     maximos: int = INFORMES_MAXIMOS) -> tuple[str, dict]:
    """Markdown con la tabla de todas las personas y el detalle de las medibles."""
    resumen = []
    for numero, lista in personas.items():
        cuadros = cuadros_de(lista, tiempos)
        inf = armar_informe(cuadros, fps, condiciones, {"Persona": f"#{numero}"})
        niveles = inf["reba"]["porcentaje_por_nivel"]
        riesgo = sum(niveles[n] for n in ("medio", "alto", "muy alto"))
        resumen.append({
            "persona": numero,
            "desde_s": round(tiempos[lista[0].indice], 1),
            "hasta_s": round(tiempos[lista[-1].indice], 1),
            "visible_s": round(len(lista) / fps, 1),
            "medida_s": inf["calidad"]["segundos_medidos"],
            "reba_maximo": inf["reba"]["maximo"],
            "reba_p90": inf["reba"]["percentil_90"],
            "riesgo_medio_o_mas": round(riesgo, 1),
            "tronco_mas_20": inf["posturas_porcentaje_tiempo"]["tronco_flexion_mas_20"],
            "informe": inf,
        })
    # Primero las que tienen muestra suficiente y más riesgo.
    resumen.sort(key=lambda r: (r["medida_s"] >= SEGUNDOS_MEDIDOS_MINIMOS, r["reba_p90"] or 0, r["medida_s"]),
                 reverse=True)
    con_muestra = [r for r in resumen if r["medida_s"] >= SEGUNDOS_MEDIDOS_MINIMOS]

    lineas = [
        "# Informe ergonómico por persona (borrador)",
        "",
        "Herramienta de apoyo al Protocolo de Ergonomía, Res. SRT 886/2015. Las mediciones son "
        "estimaciones por visión artificial: las revisa, completa y firma un profesional con "
        "conocimientos en ergonomía.",
        "",
        "## Datos del análisis",
        "",
        *[f"- **{k}:** {v}" for k, v in datos.items()],
        f"- **Duración analizada:** {len(tiempos) / fps:.1f} s",
        f"- **Personas distintas seguidas:** {len(resumen)}",
        f"- **Con postura medida al menos {SEGUNDOS_MEDIDOS_MINIMOS:.0f} s:** {len(con_muestra)}",
        "",
        "Cada persona se mide en 3D, así que vale de frente, de espaldas o de costado. El número "
        "es el que tiene en los videos. Una misma persona puede aparecer con dos números si sale "
        "del cuadro o la tapa otra por más de "
        f"{SEGUNDOS_PERDIDA:.0f} s.",
        "",
        "## Todas las personas",
        "",
        "| Persona | A la vista | Medida | REBA máx | REBA p90 | Riesgo medio o más | Tronco > 20° |",
        "|---|---|---|---|---|---|---|",
    ]

    def f(v, s=""):
        return "-" if v is None else (f"{v:.1f}{s}" if isinstance(v, float) else f"{v}{s}")

    for r in resumen:
        lineas.append(f"| #{r['persona']} | {r['desde_s']:.0f}-{r['hasta_s']:.0f} s | {f(r['medida_s'], ' s')} | "
                      f"{f(r['reba_maximo'])} | {f(r['reba_p90'])} | {f(r['riesgo_medio_o_mas'], ' %')} | "
                      f"{f(r['tronco_mas_20'], ' %')} |")
    lineas += [
        "",
        "Riesgo medio o más: % del tiempo medido con REBA de 4 o más. Las personas con menos de "
        f"{SEGUNDOS_MEDIDOS_MINIMOS:.0f} s medidos aparecen en la tabla, pero su muestra no alcanza "
        "para describir lo que hacen.",
        "",
    ]
    detalladas = con_muestra[:maximos]
    if len(con_muestra) > maximos:
        lineas += [f"Se detallan las {maximos} de mayor riesgo; el resto está en informe.json.", ""]
    for r in detalladas:
        texto = informe_markdown(r["informe"])
        # Se saca el encabezado y la firma de cada informe: van una sola vez.
        cuerpo = texto.split("## Datos del análisis", 1)[1].split("\n---\n", 1)[0]
        lineas += [f"## Persona #{r['persona']}", "", _bajar_titulos("## Datos del análisis" + cuerpo, 1), ""]
    lineas += ["---", "", "Evaluó y firma: ______________________   Matrícula: __________   Fecha: __________", ""]
    datos_json = {"datos": datos, "personas": [{k: v for k, v in r.items()} for r in resumen]}
    return "\n".join(lineas), datos_json


def guardar_csv(personas, tiempos, ruta: Path) -> None:
    columnas = [f.name for f in fields(Angulos)]
    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        w = csv.writer(archivo)
        w.writerow(["persona", "tiempo_s", "x1", "y1", "x2", "y2", "caminando", *columnas])
        filas = sorted(((o.indice, n, o) for n, lista in personas.items() for o in lista), key=lambda t: (t[0], t[1]))
        for k, numero, o in filas:
            valores = asdict(o.angulos) if o.angulos else {}
            w.writerow([numero, f"{tiempos[k]:.2f}", *[f"{v:.0f}" for v in o.caja], o.caminando, *[
                "" if valores.get(c) is None else (f"{valores[c]:.1f}" if isinstance(valores[c], float) else valores[c])
                for c in columnas]])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--salida", default=None, help="carpeta de salida (por defecto, <video>_personas)")
    p.add_argument("--ruta-modelo", default="yolo11n-pose.pt",
                   help="pesos YOLO-pose para encontrar a las personas (yolo11m-pose.pt es más lento y "
                        "algo más preciso en las cajas)")
    p.add_argument("--entrada-pose", type=int, default=1280, metavar="PX",
                   help="lado al que YOLO achica el cuadro; 1280 para ver a las personas lejanas")
    p.add_argument("--pose-3d", default="full",
                   help="modelo 3D de MediaPipe: lite, full (por defecto), heavy o la ruta a un .task")
    p.add_argument("--cuadros-por-segundo", type=float, default=5.0)
    p.add_argument("--alto-minimo", type=int, default=ALTO_MINIMO_PX, metavar="PX",
                   help="alto mínimo de la persona para medirla (más chicas sólo se siguen)")
    p.add_argument("--zona", type=zona_desde_texto, default=None,
                   help="x1,y1,x2,y2 en fracción de la imagen: sólo personas con los pies adentro")
    p.add_argument("--carga-kg", type=float, default=0.0, help="peso que manipulan (lo informa el evaluador)")
    p.add_argument("--golpes", action="store_true")
    p.add_argument("--agarre", choices=tuple(AGARRES), default="bueno")
    p.add_argument("--puesto", default="", help="nombre del sector o puesto, para el informe")
    p.add_argument("--maximo-informes", type=int, default=INFORMES_MAXIMOS,
                   help="cuántas personas se detallan en el informe")
    p.add_argument("--video-esqueleto", action="store_true",
                   help="video con los cuerpos dibujados sobre fondo negro (no muestra a nadie)")
    p.add_argument("--video-superpuesto", action="store_true",
                   help="video original con los cuerpos encima (muestra a las personas)")
    camara_fija.agregar_opciones(p)
    args = p.parse_args(argv)

    video = Path(args.video)
    salida = Path(args.salida or f"{video.with_suffix('')}_personas")
    salida.mkdir(parents=True, exist_ok=True)
    condiciones = Condiciones(args.carga_kg, args.golpes, args.agarre)
    camara = camara_fija.desde_argumentos(args)

    detector = PoseYolo(args.ruta_modelo, args.entrada_pose)
    pose3d = Pose3D(args.pose_3d)
    try:
        personas, tiempos, fps, _ = analizar_personas(str(video), detector, pose3d, camara,
                                                      args.cuadros_por_segundo, args.zona, args.alto_minimo)
    finally:
        pose3d.cerrar()
    if not tiempos:
        raise SystemExit(f"No se pudo leer ningún cuadro de {video}")

    datos = {"Video": video.name, "Sector o puesto": args.puesto or "(sin nombre)",
             "Medición": f"3D por persona (MediaPipe {args.pose_3d}), personas encontradas con YOLO",
             "Cámara": camara_fija.describir(camara)}
    if args.zona is not None:
        z = args.zona
        datos["Zona"] = f"x {z.x1:.2f}-{z.x2:.2f}, y {z.y1:.2f}-{z.y2:.2f} (fracción de la imagen)"
    texto, datos_json = informe_personas(personas, tiempos, fps, condiciones, datos, args.maximo_informes)
    (salida / "informe.md").write_text(texto, encoding="utf-8")
    (salida / "informe.json").write_text(json.dumps(datos_json, ensure_ascii=False, indent=2, default=str),
                                         encoding="utf-8")
    if not guardar_pdf(texto, salida / "informe.pdf"):
        print("Para tener el informe en PDF: pip install fpdf2")
    guardar_csv(personas, tiempos, salida / "personas.csv")
    guardar_videos(str(video), personas, tiempos, fps, condiciones,
                   str(salida / "superpuesto.mp4") if args.video_superpuesto else None,
                   str(salida / "esqueleto.mp4") if args.video_esqueleto else None)
    print(f"Informe en {salida / 'informe.md'}")


if __name__ == "__main__":
    main()
