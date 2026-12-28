"""Geometría de una cámara fija (de seguridad) y corrección de los ángulos.

Las cámaras de seguridad no filman como un celular: están a 2,5-4 m de altura,
miran hacia abajo, suelen tener lentes gran angulares con distorsión de barril y
ven a la persona en cualquier lugar del cuadro, no en el centro. Las tres cosas
deforman los ángulos que se miden sobre la imagen:

- **Inclinación hacia abajo:** un tronco vertical se ve más corto y una flexión
  se ve más grande de lo que es. A 30° de inclinación, 20° de flexión real se
  miden como 23°; a 45°, como 27° (ver `ergonomia.sensibilidad`).
- **Perspectiva:** las verticales del mundo dejan de ser verticales en la
  imagen y convergen hacia un punto de fuga. Una persona erguida en el borde
  del cuadro aparece "inclinada".
- **Distorsión del lente:** en un gran angular las rectas se curvan hacia los
  bordes.

La corrección: con la inclinación, el giro y el campo visual de la cámara se
puede reconstruir el rayo 3D de cada punto del esqueleto. Si la persona está de
costado (el control de perfil lo garantiza), su cuerpo se mueve en un plano
vertical, el plano sagital, perpendicular a la línea de visión. Cortando cada
rayo con ese plano se recuperan los puntos en el plano, y sobre ellos se miden
los ángulos como si la cámara estuviera de costado, a la altura de la cintura.

No hace falta la altura de la cámara para los ángulos: cambiar la distancia al
plano escala todos los puntos por igual, y los ángulos no cambian. La altura
sólo hace falta para ubicar a la persona sobre el piso en metros, que sirve
para la deambulación de la 2.D (y ahí además se mide el movimiento en
profundidad, que con `--ancho-escena` no se ve).

Convención del mundo: X a la derecha de la cámara (horizontal), Y hacia
adelante (horizontal), Z hacia arriba. La cámara está en el origen.

Para calibrar sin medir nada, alcanzan dos rectas verticales del lugar (una
columna, el marco de una puerta, la arista de un estante) marcadas sobre un
cuadro: su punto de fuga da la inclinación y el giro.

    python -m ergonomia.camara --ancho 1920 --alto 1080 --fov 100 \\
        --verticales "300,100,320,900;1500,80,1470,950"
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace

from .esqueleto import CONFIANZA_MINIMA, Esqueleto

# Si el rayo a la cadera baja más que esto respecto de la horizontal, la
# cámara está casi encima de la persona: el plano sagital se ve de canto y la
# flexión deja de verse. No se mide (ver el barrido de inclinación).
DEPRESION_MAXIMA = 60.0

# Con la cámara alta, la tolerancia a que la persona no esté perfectamente de
# costado se achica mucho: si gira, la flexión del tronco gana una componente
# hacia la cámara, que vista desde arriba se convierte en movimiento vertical
# en la imagen. Y como no se sabe si giró hacia la cámara o hacia el otro lado,
# no se puede corregir. Medido con `ergonomia.sensibilidad` (barrido de
# orientación): el error de tronco pasa los 2° a los 22° de giro con la cámara
# horizontal, a los 12° con 10° de inclinación, a los 7° con 20° y a los 5° con
# 30°. Esta tabla es la separación de hombros a la que se llega a ese giro
# (la menor entre 20°, 40° y 60° de flexión), y reemplaza al umbral fijo del
# control de perfil cuando se declara la cámara. Con la horizontal se deja el
# 0,25 de siempre, que salió de videos reales.
SEPARACION_POR_DEPRESION = ((0.0, 0.25), (10.0, 0.19), (20.0, 0.13), (30.0, 0.10),
                            (40.0, 0.08), (50.0, 0.07), (60.0, 0.07))
# Por encima de esto, la cámara sirve para estar de pie o sentado (2.D) y para
# contar ciclos (2.E), pero casi ningún cuadro pasa el control de perfil para
# la flexión (2.F, 2.A): el informe lo dice de entrada.
DEPRESION_APTA_FLEXION = 30.0

Vector = tuple[float, float, float]


def separacion_maxima(depresion: float) -> float:
    """Umbral del control de perfil para una persona vista con esa depresión."""
    tabla = SEPARACION_POR_DEPRESION
    if depresion <= tabla[0][0]:
        return tabla[0][1]
    for (d0, s0), (d1, s1) in zip(tabla, tabla[1:]):
        if depresion <= d1:
            return s0 + (s1 - s0) * (depresion - d0) / (d1 - d0)
    return tabla[-1][1]


def _punto(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cruz(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norma(a: Vector) -> Vector:
    largo = math.sqrt(_punto(a, a))
    return (a[0] / largo, a[1] / largo, a[2] / largo)


def _escalar(a: Vector, k: float) -> Vector:
    return (a[0] * k, a[1] * k, a[2] * k)


def _suma(*vectores: Vector) -> Vector:
    return tuple(sum(v[i] for v in vectores) for i in range(3))  # type: ignore[return-value]


@dataclass(frozen=True)
class Camara:
    """Lo que hace falta saber de una cámara fija para corregir los ángulos.

    `inclinacion`: grados hacia abajo del eje óptico respecto de la horizontal
    (0 = mira al frente; 90 = mira al piso). `giro`: grados de rotación de la
    imagen alrededor del eje óptico. `fov`: campo visual horizontal en grados
    (una cámara de seguridad con lente de 2,8 mm anda por 100-110°; una de
    4 mm, por 80-90°). `k1`, `k2`: distorsión radial del lente (modelo de
    Brown, coordenadas normalizadas; negativo = barril). `altura_m`: altura de
    la cámara sobre el piso, sólo para ubicar a la persona en metros.
    `verticales`: dos o más segmentos (x1, y1, x2, y2) en píxeles de rectas
    verticales del lugar; si están, la inclinación y el giro salen de ahí.
    """

    inclinacion: float = 0.0
    giro: float = 0.0
    fov: float = 90.0
    k1: float = 0.0
    k2: float = 0.0
    altura_m: float | None = None
    verticales: tuple[tuple[float, float, float, float], ...] = ()

    # --- intrínsecos -------------------------------------------------------

    def focal(self, ancho: int) -> float:
        return (ancho / 2.0) / math.tan(math.radians(self.fov) / 2.0)

    def _normalizado(self, u: float, v: float, ancho: int, alto: int) -> tuple[float, float]:
        """Píxel -> coordenadas normalizadas sin distorsión."""
        f = self.focal(ancho)
        xd, yd = (u - ancho / 2.0) / f, (v - alto / 2.0) / f
        if not (self.k1 or self.k2):
            return xd, yd
        # Inversa del modelo radial por punto fijo: converge en pocas vueltas
        # para las distorsiones de una cámara de seguridad.
        xu, yu = xd, yd
        for _ in range(30):
            r2 = xu * xu + yu * yu
            factor = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            if factor <= 0.1:
                break
            xu, yu = xd / factor, yd / factor
        return xu, yu

    def distorsionar(self, xu: float, yu: float, ancho: int, alto: int) -> tuple[float, float]:
        """Coordenadas normalizadas sin distorsión -> píxel (para simular)."""
        r2 = xu * xu + yu * yu
        factor = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        f = self.focal(ancho)
        return ancho / 2.0 + f * xu * factor, alto / 2.0 + f * yu * factor

    # --- extrínsecos -------------------------------------------------------

    def calibrada(self, ancho: int, alto: int) -> "Camara":
        """La misma cámara con la inclinación y el giro sacados de las verticales."""
        if len(self.verticales) < 2:
            return self
        inclinacion, giro = orientacion_por_verticales(self, self.verticales, ancho, alto)
        return replace(self, inclinacion=inclinacion, giro=giro, verticales=())

    def base(self) -> tuple[Vector, Vector, Vector]:
        """Ejes de la cámara (x a la derecha, y hacia abajo, z al frente) en el mundo."""
        t, g = math.radians(self.inclinacion), math.radians(self.giro)
        x0 = (1.0, 0.0, 0.0)
        y0 = (0.0, -math.sin(t), -math.cos(t))
        z0 = (0.0, math.cos(t), -math.sin(t))
        x = _suma(_escalar(x0, math.cos(g)), _escalar(y0, math.sin(g)))
        y = _suma(_escalar(x0, -math.sin(g)), _escalar(y0, math.cos(g)))
        return x, y, z0

    def rayo(self, u: float, v: float, ancho: int, alto: int) -> Vector:
        """Dirección en el mundo del rayo que pasa por el píxel (u, v)."""
        xn, yn = self._normalizado(u, v, ancho, alto)
        x, y, z = self.base()
        return _suma(_escalar(x, xn), _escalar(y, yn), z)

    def proyectar(self, p: Vector, ancho: int, alto: int) -> tuple[float, float] | None:
        """Punto del mundo -> píxel (con distorsión). None si queda detrás."""
        x, y, z = self.base()
        profundidad = _punto(p, z)
        if profundidad <= 1e-9:
            return None
        return self.distorsionar(_punto(p, x) / profundidad, _punto(p, y) / profundidad, ancho, alto)

    # --- lo que usa la medición --------------------------------------------

    def depresion(self, u: float, v: float, ancho: int, alto: int) -> float:
        """Grados que el rayo al píxel baja respecto de la horizontal."""
        r = self.rayo(u, v, ancho, alto)
        return math.degrees(math.atan2(-r[2], math.hypot(r[0], r[1])))

    def rectificar(self, e: Esqueleto, ancho: int, alto: int) -> Esqueleto | None:
        """Lleva el esqueleto al plano sagital, visto de costado y sin perspectiva.

        Devuelve un esqueleto en el que la vertical de la imagen es la vertical
        del mundo, en una escala parecida a la del cuadro original, para que
        `calcular_angulos` y los controles de calidad funcionen igual. None si
        no hay cadera, o si la cámara está casi encima de la persona.
        """
        cadera = _promedio(e, ("cadera_izq", "cadera_der")) or _promedio(e, ("hombro_izq", "hombro_der"))
        if cadera is None:
            return None
        depresion = self.depresion(cadera[0], cadera[1], ancho, alto)
        if depresion > DEPRESION_MAXIMA:
            return None
        r = self.rayo(cadera[0], cadera[1], ancho, alto)
        # Normal del plano sagital: la línea de visión horizontal a la persona.
        normal = _norma((r[0], r[1], 0.0))
        horizontal = _cruz(normal, (0.0, 0.0, 1.0))
        f = self.focal(ancho)

        def al_plano(u: float, v: float) -> tuple[float, float] | None:
            rayo = self.rayo(u, v, ancho, alto)
            hacia = _punto(normal, rayo)
            if hacia <= 1e-6:
                return None
            p = _escalar(rayo, 1.0 / hacia)  # plano a distancia 1
            return _punto(p, horizontal) * f, -p[2] * f

        planos: dict[str, tuple[float, float, float]] = {}
        for nombre, (u, v, conf) in e.puntos.items():
            q = al_plano(u, v)
            planos[nombre] = (u, v, 0.0) if q is None else (q[0], q[1], conf)

        # Paralaje de los dos lados. Los puntos izquierdos y derechos no están
        # en el plano medio sino a medio ancho de hombros (o de caderas) por
        # delante y por detrás, y al cortarlos con el plano el lado lejano se
        # achica hacia el centro de la imagen y el cercano se agranda. Como los
        # hombros son más anchos que la cadera, el tronco de cada lado sale
        # torcido: con 30° de inclinación, 60° de flexión se medían como 58°.
        # Se corrige llevando cada lado al plano medio con el corrimiento del
        # par del que cuelga: el tronco y el brazo con el de los hombros, la
        # pierna con el de la cadera, la cabeza con el de las orejas.
        def corrimientos(par: str) -> dict[str, tuple[float, float]]:
            izq, der = e.punto(par + "_izq"), e.punto(par + "_der")
            if izq is None or der is None:
                return {}
            medio = al_plano((izq[0] + der[0]) / 2.0, (izq[1] + der[1]) / 2.0)
            if medio is None:
                return {}
            return {lado: (planos[f"{par}_{lado}"][0] - medio[0], planos[f"{par}_{lado}"][1] - medio[1])
                    for lado in ("izq", "der")}

        # La separación de hombros del control de perfil se mide antes de
        # llevarlos al plano medio, que por construcción la deja en cero.
        separacion = None
        hi, hd, ci, cd = (planos.get(n) for n in ("hombro_izq", "hombro_der", "cadera_izq", "cadera_der"))
        if all(p is not None and p[2] >= CONFIANZA_MINIMA for p in (hi, hd)):
            lado_ref = (hi, ci) if ci is not None and ci[2] >= CONFIANZA_MINIMA else (hd, cd)
            if lado_ref[1] is not None and lado_ref[1][2] >= CONFIANZA_MINIMA:
                largo = math.hypot(lado_ref[0][0] - lado_ref[1][0], lado_ref[0][1] - lado_ref[1][1])
                if largo > 0:
                    separacion = abs(hi[0] - hd[0]) / largo

        hombros, caderas, orejas = corrimientos("hombro"), corrimientos("cadera"), corrimientos("oreja")
        for nombre, (x, y, c) in list(planos.items()):
            if "_" not in nombre:
                continue
            parte, lado = nombre.rsplit("_", 1)
            fuente = (orejas if parte == "oreja" else
                      caderas if parte in ("cadera", "rodilla", "tobillo") else hombros)
            dx, dy = fuente.get(lado, (0.0, 0.0))
            planos[nombre] = (x - dx, y - dy, c)

        # Se desplaza para que la cadera quede donde estaba en el cuadro: los
        # controles que usan posiciones (saltos, centro) siguen leyendo lo mismo.
        nueva = _promedio(Esqueleto(planos), ("cadera_izq", "cadera_der")) or \
            _promedio(Esqueleto(planos), ("hombro_izq", "hombro_der"))
        dx, dy = cadera[0] - nueva[0], cadera[1] - nueva[1]
        return Esqueleto({n: (x + dx, y + dy, c) for n, (x, y, c) in planos.items()},
                         separacion_hombros=separacion,
                         separacion_maxima=separacion_maxima(depresion), depresion=depresion,
                         caja=e.caja)

    def posicion_en_piso(self, e: Esqueleto, ancho: int, alto: int) -> tuple[float, float] | None:
        """Dónde está parada la persona, en metros sobre el piso. Necesita la altura."""
        if not self.altura_m:
            return None
        pie = _promedio(e, ("tobillo_izq", "tobillo_der"))
        if pie is None:
            return None
        r = self.rayo(pie[0], pie[1], ancho, alto)
        if r[2] >= -1e-6:
            return None  # el rayo no baja: no toca el piso
        t = self.altura_m / -r[2]
        return r[0] * t, r[1] * t


def _promedio(e: Esqueleto, nombres) -> tuple[float, float] | None:
    vistos = [e.punto(n) for n in nombres]
    vistos = [p for p in vistos if p is not None]
    if not vistos:
        return None
    return sum(p[0] for p in vistos) / len(vistos), sum(p[1] for p in vistos) / len(vistos)


def _punto_de_fuga(lineas: list[tuple[Vector, float]]) -> Vector:
    """Punto de fuga común a varias rectas, por mínimos cuadrados robustos.

    Cada recta va en homogéneas (normalizada) con su peso. El punto de fuga v
    minimiza la suma de (l·v)² con |v| = 1: es el autovector de menor
    autovalor de la suma de l lᵀ. Después se repesa (Tukey) para que las
    rectas que no son verticales de verdad (una persona agachada, una
    detección mala) no tiren del resultado.
    """
    import numpy as np

    L = np.array([l for l, _ in lineas], dtype=float)
    w = np.array([peso for _, peso in lineas], dtype=float)
    activos = w.copy()
    v = None
    for _ in range(10):
        M = (L * activos[:, None]).T @ L
        _, vectores = np.linalg.eigh(M)
        v = vectores[:, 0]
        residuos = np.abs(L @ v)
        escala = 1.4826 * np.median(residuos) + 1e-9
        u = residuos / (4.685 * escala)
        activos = w * np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        if activos.sum() <= 0:
            activos = w
            break
    return tuple(float(x) for x in v)


def _orientacion(fuga: Vector) -> tuple[float, float]:
    abajo = _norma(fuga)
    if abajo[1] < 0:
        abajo = _escalar(abajo, -1.0)  # se busca la vertical que apunta hacia abajo
    inclinacion = math.degrees(math.asin(max(-1.0, min(1.0, abajo[2]))))
    giro = math.degrees(math.atan2(abajo[0], abajo[1]))
    return inclinacion, giro


def _linea(camara: "Camara", x1, y1, x2, y2, ancho: int, alto: int) -> tuple[Vector, float]:
    a = (*camara._normalizado(x1, y1, ancho, alto), 1.0)
    b = (*camara._normalizado(x2, y2, ancho, alto), 1.0)
    return _norma(_cruz(a, b)), math.hypot(a[0] - b[0], a[1] - b[1])


def orientacion_por_verticales(camara: Camara, segmentos, ancho: int, alto: int) -> tuple[float, float]:
    """Inclinación y giro de la cámara a partir de rectas verticales del lugar.

    Las verticales del mundo convergen en la imagen hacia un punto de fuga. La
    dirección de ese punto, en coordenadas de cámara, es la vertical, y de ahí
    salen la inclinación y el giro. Se trabaja en coordenadas homogéneas, así
    que también anda cuando las rectas son casi paralelas (cámara horizontal).
    Con más de dos rectas se ajustan todas juntas, pesadas por su largo.
    """
    lineas = [_linea(camara, *seg, ancho, alto) for seg in segmentos]
    if len(lineas) < 2:
        raise ValueError("Hacen falta al menos dos rectas verticales.")
    if all(abs(_punto(lineas[0][0], l)) > 1 - 1e-12 for l, _ in lineas[1:]):
        raise ValueError("Las rectas verticales marcadas son la misma recta.")
    return _orientacion(_punto_de_fuga(lineas))


CONFIANZA_CALIBRACION = 0.5


def eje_de_pie(e: Esqueleto, confianza: float = CONFIANZA_CALIBRACION):
    """Recta de los tobillos a los hombros de una persona parada, o None.

    Una persona de pie es una vertical del lugar que la cámara ya ve: con
    muchas se calibra la inclinación sin marcar nada a mano (la idea de Lv,
    Zhao y Nevatia, 2006, para cámaras de vigilancia).
    """
    def par(nombre):
        a, b = e.puntos.get(nombre + "_izq"), e.puntos.get(nombre + "_der")
        if a is None or b is None or min(a[2], b[2]) < confianza:
            return None
        return (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0
    pies, hombros = par("tobillo"), par("hombro")
    if pies is None or hombros is None or hombros[1] >= pies[1]:
        return None
    return (*pies, *hombros)


def orientacion_por_personas(camara: Camara, esqueletos, ancho: int, alto: int,
                             alto_minimo_px: float = 40.0) -> tuple[float, float, int]:
    """Inclinación y giro a partir de las personas paradas o caminando.

    Devuelve también cuántas rectas se usaron. Funciona mejor con gente
    caminando por distintas partes del cuadro: si todas están en el mismo
    lugar las rectas son casi la misma y el punto de fuga queda mal
    condicionado. Las posturas agachadas se descartan solas por el ajuste
    robusto mientras sean minoría.
    """
    lineas = []
    for e in esqueletos:
        eje = eje_de_pie(e)
        if eje is None or math.hypot(eje[2] - eje[0], eje[3] - eje[1]) < alto_minimo_px:
            continue
        lineas.append(_linea(camara, *eje, ancho, alto))
    if len(lineas) < 10:
        raise ValueError(f"Hay sólo {len(lineas)} personas de cuerpo entero: hacen falta al menos 10.")
    return (*_orientacion(_punto_de_fuga(lineas)), len(lineas))


def _segmentos(texto: str) -> tuple[tuple[float, float, float, float], ...]:
    salida = []
    for parte in texto.split(";"):
        numeros = [float(n) for n in parte.replace(" ", "").split(",") if n]
        if len(numeros) != 4:
            raise argparse.ArgumentTypeError(f"Cada vertical son cuatro números x1,y1,x2,y2: {parte!r}")
        salida.append(tuple(numeros))
    return tuple(salida)


def agregar_opciones(p: argparse.ArgumentParser) -> None:
    """Opciones de cámara fija, compartidas por analizar y jornada."""
    g = p.add_argument_group("cámara fija (de seguridad)")
    g.add_argument("--camara-inclinacion", type=float, default=None,
                   help="grados que la cámara mira hacia abajo (0 = horizontal)")
    g.add_argument("--camara-giro", type=float, default=0.0, help="grados de giro de la imagen")
    g.add_argument("--camara-fov", type=float, default=None,
                   help="campo visual horizontal en grados (2,8 mm ~ 100-110; 4 mm ~ 80-90)")
    g.add_argument("--camara-altura", type=float, default=None,
                   help="metros de la cámara sobre el piso: da la deambulación en metros reales")
    g.add_argument("--distorsion", type=float, nargs=2, default=None, metavar=("K1", "K2"),
                   help="distorsión radial del lente (negativo = barril)")
    g.add_argument("--verticales", type=_segmentos, default=None,
                   help="dos rectas verticales del lugar 'x1,y1,x2,y2;x3,y3,x4,y4' en píxeles: "
                        "calibran la inclinación y el giro")


def desde_argumentos(args) -> Camara | None:
    """La cámara que describen las opciones, o None si no se dio ninguna."""
    datos = (args.camara_inclinacion, args.camara_fov, args.camara_altura, args.distorsion, args.verticales)
    if all(d is None for d in datos):
        return None
    k1, k2 = args.distorsion or (0.0, 0.0)
    return Camara(inclinacion=args.camara_inclinacion or 0.0, giro=args.camara_giro or 0.0,
                  fov=args.camara_fov or 90.0, k1=k1, k2=k2, altura_m=args.camara_altura,
                  verticales=args.verticales or ())


def describir(camara: Camara | None) -> str:
    if camara is None:
        return "sin corregir (se supone cámara de costado, a la altura de la cintura)"
    texto = f"inclinación {camara.inclinacion:.1f}°, giro {camara.giro:.1f}°, campo visual {camara.fov:.0f}°"
    if camara.k1 or camara.k2:
        texto += f", distorsión k1={camara.k1:g} k2={camara.k2:g}"
    if camara.altura_m:
        texto += f", altura {camara.altura_m:g} m"
    return texto


def _calibrar_con_video(camara: Camara, args) -> tuple[float, float, int]:
    import cv2

    from .pose import crear_modelo

    modelo = crear_modelo(args.modelo, args.ruta_modelo, personas=8, entrada=args.entrada_pose)
    video = cv2.VideoCapture(args.video)
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    paso = max(1, round(fps / args.cuadros_por_segundo))
    esqueletos, indice = [], 0
    try:
        while True:
            ok, imagen = video.read()
            if not ok:
                break
            if indice % paso == 0:
                todos = (modelo.estimar_todos(imagen, int(indice * 1000 / fps))
                         if hasattr(modelo, "estimar_todos") else [modelo.estimar(imagen, 0)])
                esqueletos += [e for e in todos if e is not None]
                alto, ancho = imagen.shape[:2]
            indice += 1
    finally:
        video.release()
        modelo.cerrar()
    if not esqueletos:
        raise SystemExit("No se detectó a nadie en el video.")
    if args.ancho != ancho or args.alto != alto:
        print(f"(el video es de {ancho}x{alto}; se usa eso)")
    return orientacion_por_personas(camara, esqueletos, ancho, alto)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ancho", type=int, default=1920, help="ancho de la imagen en píxeles")
    p.add_argument("--alto", type=int, default=1080, help="alto de la imagen en píxeles")
    p.add_argument("--fov", type=float, default=90.0, help="campo visual horizontal en grados")
    p.add_argument("--distorsion", type=float, nargs=2, default=(0.0, 0.0), metavar=("K1", "K2"))
    p.add_argument("--verticales", type=_segmentos, default=None,
                   help="'x1,y1,x2,y2;x3,y3,x4,y4' en píxeles")
    p.add_argument("--video", default=None,
                   help="en vez de marcar verticales, calibrar con las personas que caminan en el video")
    p.add_argument("--cuadros-por-segundo", type=float, default=2.0)
    p.add_argument("--modelo", choices=("yolo", "mediapipe"), default="yolo")
    p.add_argument("--ruta-modelo", default=None)
    p.add_argument("--entrada-pose", type=int, default=1280,
                   help="lado al que YOLO achica el cuadro (las personas lejanas necesitan 1280)")
    args = p.parse_args(argv)
    camara = Camara(fov=args.fov, k1=args.distorsion[0], k2=args.distorsion[1])
    if args.video:
        inclinacion, giro, n = _calibrar_con_video(camara, args)
        print(f"Calibrado con {n} personas de cuerpo entero.")
    elif args.verticales:
        inclinacion, giro = orientacion_por_verticales(camara, args.verticales, args.ancho, args.alto)
    else:
        p.error("Hace falta --verticales o --video.")
    print(f"Inclinación: {inclinacion:.1f}° hacia abajo. Giro: {giro:.1f}°.")
    print(f"Para medir: --camara-fov {args.fov:g} --camara-inclinacion {inclinacion:.1f} "
          f"--camara-giro {giro:.1f}")


if __name__ == "__main__":
    main()
