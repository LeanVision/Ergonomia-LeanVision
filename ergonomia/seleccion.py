"""Elegir al trabajador del puesto cuando la cámara ve a varias personas.

Con el celular, el que filma encuadra al trabajador y "la persona más grande"
alcanza. Una cámara de seguridad ve todo el sector: compañeros que pasan, un
supervisor, alguien en el puesto de al lado. Tomar el más grande de cada
cuadro mezcla a varias personas en la misma serie de ángulos, y el informe
describe a nadie.

Dos herramientas, que se combinan:

- **Zona del puesto** (`--zona x1,y1,x2,y2`, en fracción del ancho y del alto):
  sólo cuenta quien tiene los pies adentro. Los pies y no la caja, porque
  quien pasa por delante tapa la zona con el cuerpo pero pisa en otro lado.
- **Continuidad:** entre cuadros se sigue a la persona más cercana a la del
  cuadro anterior, aunque otra sea más grande. Si la anterior desaparece por
  más de unos segundos, se vuelve a elegir.

Con una persona más grande que entra a la zona no se salta a ella mientras la
seguida siga a la vista: eso es lo que contaba el informe como "cambio de
persona o de toma".
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

from .esqueleto import Esqueleto

# Más que esto (fracción de la diagonal) entre cuadros seguidos no es la misma
# persona moviéndose, es otra. Igual que el salto del informe.
SALTO_MAXIMO = 0.15
# Si la seguida no aparece en tantos segundos, se elige de nuevo.
SEGUNDOS_PERDIDA = 3.0


@dataclass(frozen=True)
class Zona:
    x1: float
    y1: float
    x2: float
    y2: float

    def contiene(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


def zona_desde_texto(texto: str) -> Zona:
    numeros = [float(n) for n in texto.replace(" ", "").split(",") if n]
    if len(numeros) != 4 or not all(0.0 <= n <= 1.0 for n in numeros):
        raise argparse.ArgumentTypeError(
            "La zona son cuatro números entre 0 y 1: x1,y1,x2,y2 (fracción del ancho y del alto)")
    x1, y1, x2, y2 = numeros
    return Zona(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def pies(e: Esqueleto) -> tuple[float, float] | None:
    """Dónde pisa la persona: los tobillos, o el borde de abajo de su caja."""
    tobillos = [p for p in (e.punto("tobillo_izq"), e.punto("tobillo_der")) if p is not None]
    if tobillos:
        return (sum(p[0] for p in tobillos) / len(tobillos), max(p[1] for p in tobillos))
    if e.caja is not None:
        x1, _, x2, y2 = e.caja
        return (x1 + x2) / 2.0, y2
    return None


def centro(e: Esqueleto) -> tuple[float, float] | None:
    vistos = [p for p in (e.punto(n) for n in ("cadera_izq", "cadera_der", "hombro_izq", "hombro_der"))
              if p is not None]
    if not vistos:
        return None
    return sum(p[0] for p in vistos) / len(vistos), sum(p[1] for p in vistos) / len(vistos)


def tamano(e: Esqueleto) -> float:
    if e.caja is not None:
        x1, y1, x2, y2 = e.caja
        return abs(x2 - x1) * abs(y2 - y1)
    puntos = [e.punto(n) for n in e.puntos]
    puntos = [p for p in puntos if p is not None]
    if len(puntos) < 2:
        return 0.0
    xs, ys = [p[0] for p in puntos], [p[1] for p in puntos]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def elegir(candidatos: list[Esqueleto], ancho: int, alto: int, zona: Zona | None = None,
           anterior: tuple[float, float] | None = None) -> Esqueleto | None:
    """La persona del puesto entre las detectadas en un cuadro."""
    if zona is not None:
        adentro = []
        for e in candidatos:
            p = pies(e)
            if p is not None and zona.contiene(p[0] / ancho, p[1] / alto):
                adentro.append(e)
        candidatos = adentro
    if not candidatos:
        return None
    if anterior is not None:
        diagonal = math.hypot(ancho, alto)
        cercanos = []
        for e in candidatos:
            c = centro(e)
            if c is not None:
                distancia = math.hypot(c[0] - anterior[0], c[1] - anterior[1]) / diagonal
                if distancia <= SALTO_MAXIMO:
                    cercanos.append((distancia, e))
        if cercanos:
            return min(cercanos, key=lambda par: par[0])[1]
    return max(candidatos, key=tamano)


class Seguidor:
    """Envuelve un modelo de pose para que devuelva siempre al mismo trabajador.

    Tiene la misma interfaz que los modelos (`estimar`, `cerrar`), así que
    `analizar` y `jornada` no cambian. Si el modelo sabe devolver a todas las
    personas (`estimar_todos`), elige entre ellas; si no, usa lo que devuelva.
    Si el modelo sabe `refinar` y la persona elegida es chica, la vuelve a
    medir sobre un recorte agrandado del cuadro: en una cámara de seguridad el
    trabajador suele ocupar menos de 200 px de alto, y ahí los puntos salen
    mucho más ruidosos (ver el barrido de tamaño de ergonomia.sensibilidad).
    """

    def __init__(self, modelo, zona: Zona | None = None, refinar_por_debajo_px: int = 0):
        self.modelo = modelo
        self.zona = zona
        self.refinar_por_debajo_px = refinar_por_debajo_px
        self._anterior: tuple[float, float] | None = None
        self._visto_ms: int | None = None
        self.refinados = 0

    def cerrar(self) -> None:
        self.modelo.cerrar()

    def estimar(self, cuadro_bgr, tiempo_ms: int) -> Esqueleto | None:
        alto, ancho = cuadro_bgr.shape[:2]
        if hasattr(self.modelo, "estimar_todos"):
            candidatos = self.modelo.estimar_todos(cuadro_bgr, tiempo_ms)
        else:
            uno = self.modelo.estimar(cuadro_bgr, tiempo_ms)
            candidatos = [uno] if uno is not None else []

        if self._visto_ms is not None and tiempo_ms - self._visto_ms > SEGUNDOS_PERDIDA * 1000:
            self._anterior = None
        elegido = elegir(candidatos, ancho, alto, self.zona, self._anterior)
        if elegido is None:
            return None

        if (self.refinar_por_debajo_px and hasattr(self.modelo, "refinar") and elegido.caja is not None
                and abs(elegido.caja[3] - elegido.caja[1]) < self.refinar_por_debajo_px):
            refinado = self.modelo.refinar(cuadro_bgr, elegido.caja, tiempo_ms)
            if refinado is not None:
                elegido = refinado
                self.refinados += 1

        c = centro(elegido)
        if c is not None:
            self._anterior, self._visto_ms = c, tiempo_ms
        return elegido


def agregar_opciones(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("varias personas en cuadro")
    g.add_argument("--zona", type=zona_desde_texto, default=None,
                   help="zona del puesto 'x1,y1,x2,y2' en fracción de la imagen: sólo cuenta "
                        "quien tiene los pies adentro")
    g.add_argument("--entrada-pose", type=int, default=640, metavar="PX",
                   help="lado al que YOLO achica el cuadro; con cámaras de seguridad, 1280 (más "
                        "lento, pero con 640 no ve a las personas chicas)")
    g.add_argument("--refinar-chicos", type=int, default=0, metavar="PX",
                   help="si la persona mide menos de PX de alto, volver a medirla sobre un "
                        "recorte agrandado (sólo YOLO; p. ej. 300)")


def crear(crear_modelo, nombre: str, ruta: str | None, args):
    """El modelo de pose con las opciones de esta sección.

    Sólo pasa las opciones que cambian algo, para que un `crear_modelo`
    reemplazado en las pruebas con menos argumentos siga andando.
    """
    extra = {}
    if args.zona is not None or args.refinar_chicos > 0:
        extra["personas"] = 4
    if args.entrada_pose != 640:
        extra["entrada"] = args.entrada_pose
    return crear_modelo(nombre, ruta, **extra)
