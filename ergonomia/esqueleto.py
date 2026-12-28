"""Esqueleto de una persona en un cuadro y los ángulos por segmento.

Los modelos de pose devuelven puntos en coordenadas de imagen (x a la
derecha, y hacia ABAJO). Todo lo de acá trabaja en 2D y supone la cámara de
COSTADO al trabajador: de frente, la flexión de tronco, cuello y brazo casi
no se ve en la imagen y los ángulos salen chicos aunque la postura sea mala.

Convención de signos: positivo = flexión (hacia adelante, hacia donde mira la
persona); negativo = extensión (hacia atrás).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# Nombres comunes a todos los modelos. YOLO-pose trae los 17 de COCO;
# MediaPipe trae 33, de los que se mapean estos más los dedos índice (que
# permiten medir la muñeca).
PUNTOS = (
    "nariz", "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der",
    "muneca_izq", "muneca_der", "indice_izq", "indice_der",
    "cadera_izq", "cadera_der", "rodilla_izq", "rodilla_der",
    "tobillo_izq", "tobillo_der",
)

# Por debajo de esta confianza el punto se toma como no visto.
CONFIANZA_MINIMA = 0.3


@dataclass
class Esqueleto:
    """Puntos de una persona: nombre -> (x, y, confianza) en píxeles."""

    puntos: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Si viene de `Camara.rectificar`: la separación de hombros medida antes de
    # llevar los dos lados al plano medio (ahí se superponen siempre).
    separacion_hombros: float | None = None
    # Y el umbral del control de perfil para la inclinación con que se la ve,
    # más esa inclinación (grados bajo la horizontal del rayo a la cadera).
    separacion_maxima: float | None = None
    depresion: float | None = None
    # Caja de la persona en el cuadro (x1, y1, x2, y2), si el modelo la da.
    caja: tuple[float, float, float, float] | None = None

    def punto(self, nombre: str) -> tuple[float, float] | None:
        p = self.puntos.get(nombre)
        if p is None or p[2] < CONFIANZA_MINIMA:
            return None
        return p[0], p[1]

    def confianza_lado(self, lado: str) -> float:
        sufijo = "_izq" if lado == "izq" else "_der"
        nombres = [n for n in PUNTOS if n.endswith(sufijo)]
        return sum(self.puntos.get(n, (0, 0, 0.0))[2] for n in nombres) / len(nombres)


@dataclass
class Angulos:
    """Ángulos en grados de un lado del cuerpo. None = no se pudo medir."""

    tronco: float | None = None      # flexión respecto de la vertical
    cuello: float | None = None      # flexión respecto del tronco
    brazo: float | None = None       # flexión del hombro respecto del tronco
    antebrazo: float | None = None   # flexión del codo (0 = brazo estirado)
    muneca: float | None = None      # desvío de la mano respecto del antebrazo
    rodilla: float | None = None     # flexión de rodilla (0 = pierna estirada)
    altura_muneca: float | None = None  # muñeca sobre la cadera, en largos de tronco
    muneca_sobre_piso: float | None = None  # muñeca sobre el tobillo, en largos de tronco
    # Distancia horizontal entre los dos hombros, en largos de tronco. De
    # costado los hombros se superponen (cerca de 0); de frente o de
    # espaldas quedan separados (más de 0,5). Sirve para avisar que los
    # ángulos de flexión no son confiables.
    separacion_hombros: float | None = None
    # Umbral del control de perfil para este cuadro; None = el fijo del informe.
    separacion_maxima: float | None = None
    # Grados que la cámara mira hacia abajo a la persona (None = sin cámara declarada).
    depresion: float | None = None
    sentado: bool | None = None
    # Sólo en la medición 3D (ergonomia.pose3d), que ve a la persona desde
    # cualquier lado: inclinación lateral y giro del tronco, brazo separado
    # del cuerpo y de qué lado está el brazo informado (el peor de los dos).
    tronco_lateral: float | None = None
    tronco_giro: float | None = None
    brazo_abducido: bool | None = None
    lado: str | None = None
    metodo: str | None = None  # "3d" o None (2D de costado)


def _resta(a, b):
    return a[0] - b[0], a[1] - b[1]


def _angulo_firmado(desde, hacia) -> float:
    """Ángulo en grados para girar el vector `desde` hasta `hacia` (-180..180)."""
    return math.degrees(math.atan2(desde[0] * hacia[1] - desde[1] * hacia[0],
                                   desde[0] * hacia[0] + desde[1] * hacia[1]))


def _flexion(a, vertice, b) -> float:
    """180 menos el ángulo interior en `vertice`: 0 = segmentos alineados."""
    return 180.0 - abs(_angulo_firmado(_resta(a, vertice), _resta(b, vertice)))


# Para confiar en un cuadro hace falta ver el cuerpo entero y a un tamaño
# razonable. Medido en videos reales: con la persona entera en cuadro el
# tronco ocupa 15-20 % del alto de la imagen y las piernas salen con
# confianza 0,8-1,0; en primeros planos los tobillos bajan a ~0,3 (el modelo
# los inventa) y en detecciones falsas sobre objetos el tronco mide 2-3 %.
TRONCO_MINIMO = 0.06    # largo del tronco, en fracción del alto de la imagen
CONFIANZA_PIERNAS = 0.5


def cuerpo_entero(e: Esqueleto, alto_imagen: int) -> bool:
    """Cuerpo entero a la vista y no demasiado lejos (la pierna más visible alcanza)."""
    def conf(nombre):
        return e.puntos.get(nombre, (0, 0, 0.0))[2]

    piernas = any(min(conf("rodilla" + s), conf("tobillo" + s)) >= CONFIANZA_PIERNAS for s in ("_izq", "_der"))
    # Largo real y no sólo vertical: agachado a 90° el tronco queda horizontal.
    largos = [math.dist(e.punto("hombro" + s), e.punto("cadera" + s))
              for s in ("_izq", "_der") if e.punto("hombro" + s) and e.punto("cadera" + s)]
    return piernas and bool(largos) and max(largos) >= TRONCO_MINIMO * alto_imagen


def postura_posible(a: Angulos) -> bool:
    """Descarta esqueletos imposibles al trabajar, como la cadera por encima de
    los hombros (tronco cerca de ±180°): son errores del modelo de pose."""
    return a.tronco is None or -60.0 <= a.tronco <= 150.0


def elegir_lado(esqueleto: Esqueleto) -> str:
    """El lado más visto por la cámara (el otro queda tapado por el cuerpo)."""
    return "izq" if esqueleto.confianza_lado("izq") >= esqueleto.confianza_lado("der") else "der"


def _mira_a_la_derecha(e: Esqueleto, hombro, cadera, s: str) -> bool | None:
    """Hacia dónde mira la persona en la imagen, por la nariz o los pies."""
    nariz = e.punto("nariz")
    if nariz is not None and abs(nariz[0] - hombro[0]) > 1:
        return nariz[0] > hombro[0]
    # Sin cara visible: los pies apuntan hacia adelante, pero en 2D sólo
    # tenemos tobillos; usamos la rodilla, que al flexionar va hacia adelante.
    rodilla = e.punto("rodilla" + s)
    if rodilla is not None and abs(rodilla[0] - cadera[0]) > 1:
        return rodilla[0] > cadera[0]
    return None


@dataclass
class Medicion:
    """Lo medible de un cuadro, ya pasado por los controles de calidad."""

    esqueleto: Esqueleto | None = None  # None = no se mide ni se dibuja
    angulos: Angulos | None = None
    centro: tuple[float, float] | None = None  # cadera, en fracción del ancho y alto
    cuerpo_entero: bool = True
    lado: str | None = None
    piso: tuple[float, float] | None = None  # metros sobre el piso, con cámara calibrada
    vista_cenital: bool = False  # la cámara está casi encima: no se mide la flexión


def medir_cuadro(e: Esqueleto | None, alto: int, ancho: int, lado: str | None,
                 camara=None) -> Medicion:
    """Aplica los controles de calidad a un cuadro y devuelve lo medible.

    `lado` se pasa fijo entre cuadros: elegirlo de nuevo en medio de una serie
    mezclaría los dos brazos. Con None se elige el que mira a la cámara.

    Con `camara` (una `ergonomia.camara.Camara`), los ángulos se miden sobre el
    esqueleto llevado al plano sagital: así se corrige la inclinación, la
    perspectiva y la distorsión de una cámara de seguridad. Los controles de
    tamaño y la posición siguen saliendo del cuadro original.
    """
    if e is None:
        return Medicion(lado=lado)
    if camara is not None:
        from .camara import DEPRESION_MAXIMA  # aquí: camara importa este módulo
        cadera = e.punto("cadera_izq") or e.punto("cadera_der")
        if cadera is not None and camara.depresion(cadera[0], cadera[1], ancho, alto) > DEPRESION_MAXIMA:
            # Cámara casi encima de la persona: la flexión no se ve. Va antes
            # del control de cuerpo entero porque desde arriba la persona se
            # ve corta, y así el informe lo cuenta por su causa.
            return Medicion(lado=lado, piso=camara.posicion_en_piso(e, ancho, alto), vista_cenital=True)
    medible = e
    piso = None
    if camara is not None:
        piso = camara.posicion_en_piso(e, ancho, alto)
        medible = camara.rectificar(e, ancho, alto)
        if medible is None:
            return Medicion(cuerpo_entero=False, lado=lado, piso=piso)
    # Con una cámara alta el tronco se ve acortado (a 45° hacia abajo, casi a
    # la mitad) y el control de tamaño descartaba a todos: se lo aplica al
    # esqueleto ya llevado al plano sagital, que tiene el largo real a esa
    # distancia.
    if not cuerpo_entero(medible, alto):
        # Primer plano, persona cortada o detección falsa sobre un objeto: los
        # ángulos saldrían inventados.
        return Medicion(cuerpo_entero=False, lado=lado, piso=piso)

    lado = lado or elegir_lado(medible)
    angulos = calcular_angulos(medible, lado)
    if not postura_posible(angulos):
        return Medicion(cuerpo_entero=False, lado=lado)
    cadera = e.punto("cadera_izq") or e.punto("cadera_der")
    centro = (cadera[0] / ancho, cadera[1] / alto) if cadera else None
    # Se devuelve el esqueleto del cuadro, no el rectificado: es el que se dibuja.
    return Medicion(e, angulos, centro, True, lado, piso)


def calcular_angulos(e: Esqueleto, lado: str) -> Angulos:
    s = "_izq" if lado == "izq" else "_der"
    hombro, cadera = e.punto("hombro" + s), e.punto("cadera" + s)
    if hombro is None or cadera is None:
        return Angulos()
    derecha = _mira_a_la_derecha(e, hombro, cadera, s)
    if derecha is None:
        return Angulos()
    hombro_izq, hombro_der = e.punto("hombro_izq"), e.punto("hombro_der")
    largo = math.hypot(hombro[0] - cadera[0], hombro[1] - cadera[1])
    separacion = (abs(hombro_izq[0] - hombro_der[0]) / largo
                  if hombro_izq is not None and hombro_der is not None and largo > 0 else None)
    if e.separacion_hombros is not None:
        separacion = e.separacion_hombros

    # Si mira a la izquierda, se espeja en x: así "adelante" siempre es +x y
    # una flexión es siempre un giro en el mismo sentido.
    signo_x = 1.0 if derecha else -1.0

    def p(nombre):
        q = e.punto(nombre + s)
        return None if q is None else (q[0] * signo_x, q[1])

    hombro, cadera = p("hombro"), p("cadera")
    codo, muneca, indice = p("codo"), p("muneca"), p("indice")
    rodilla, tobillo, oreja = p("rodilla"), p("tobillo"), p("oreja")

    arriba = (0.0, -1.0)
    tronco_vec = _resta(hombro, cadera)
    largo_tronco = math.hypot(*tronco_vec)
    a = Angulos(separacion_hombros=separacion, separacion_maxima=e.separacion_maxima,
                depresion=e.depresion)
    # Con y hacia abajo y "adelante" = +x, un giro desde arriba hacia
    # adelante da ángulo positivo: es la flexión.
    a.tronco = _angulo_firmado(arriba, tronco_vec)
    if oreja is not None:
        a.cuello = _angulo_firmado(tronco_vec, _resta(oreja, hombro))
    if codo is not None:
        abajo_tronco = _resta(cadera, hombro)
        # Desde "colgando a lo largo del tronco" hacia adelante es negativo
        # en este giro, por eso el signo.
        a.brazo = -_angulo_firmado(abajo_tronco, _resta(codo, hombro))
        if muneca is not None:
            a.antebrazo = _flexion(hombro, codo, muneca)
            if indice is not None:
                a.muneca = _flexion(codo, muneca, indice)
    if muneca is not None and largo_tronco > 0:
        a.altura_muneca = (cadera[1] - muneca[1]) / largo_tronco
    if muneca is not None and tobillo is not None and largo_tronco > 0:
        # Contra el tobillo y no contra la cadera: en cuclillas la cadera baja
        # con las manos y la altura sobre la cadera no muestra que se agachó.
        a.muneca_sobre_piso = (tobillo[1] - muneca[1]) / largo_tronco
    if rodilla is not None and tobillo is not None:
        a.rodilla = _flexion(cadera, rodilla, tobillo)
        muslo = _resta(rodilla, cadera)
        # Sentado: el muslo queda más cerca de la horizontal que de la vertical.
        a.sentado = abs(muslo[0]) > abs(muslo[1])
    return a
