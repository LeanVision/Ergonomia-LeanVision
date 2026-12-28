"""Elegir al trabajador del puesto cuando la cámara ve a varias personas."""

from types import SimpleNamespace

import pytest

from ergonomia import seleccion
from ergonomia.esqueleto import Esqueleto

ANCHO, ALTO = 1000, 1000


def persona(x, y, alto=300):
    """Una persona parada con los pies en (x, y) y la caja de `alto` px."""
    puntos = {"tobillo_izq": (x - 10, y, 0.9), "tobillo_der": (x + 10, y, 0.9),
              "cadera_izq": (x - 15, y - alto / 2, 0.9), "cadera_der": (x + 15, y - alto / 2, 0.9),
              "hombro_izq": (x - 20, y - alto * 0.8, 0.9), "hombro_der": (x + 20, y - alto * 0.8, 0.9)}
    return Esqueleto(puntos, caja=(x - 40, y - alto, x + 40, y))


def test_la_zona_deja_afuera_a_quien_pasa():
    zona = seleccion.zona_desde_texto("0,0.5,0.5,1")
    grande_afuera = persona(800, 900, alto=600)
    chico_adentro = persona(200, 900, alto=200)
    assert seleccion.elegir([grande_afuera, chico_adentro], ANCHO, ALTO, zona) is chico_adentro


def test_sin_zona_elige_al_mas_grande():
    a, b = persona(200, 900, 200), persona(700, 900, 400)
    assert seleccion.elegir([a, b], ANCHO, ALTO) is b


def test_sigue_al_mismo_aunque_se_acerque_otro_mas_grande():
    a, b = persona(200, 900, 200), persona(700, 900, 400)
    anterior = seleccion.centro(a)
    assert seleccion.elegir([a, b], ANCHO, ALTO, anterior=anterior) is a


def test_zona_mal_escrita():
    with pytest.raises(Exception):
        seleccion.zona_desde_texto("0,0,2,1")


class Modelo:
    def __init__(self, cuadros):
        self.cuadros = iter(cuadros)
        self.refinadas = 0

    def estimar_todos(self, imagen, tiempo_ms):
        return next(self.cuadros)

    def refinar(self, imagen, caja, tiempo_ms):
        self.refinadas += 1
        return persona((caja[0] + caja[2]) / 2, caja[3], alto=caja[3] - caja[1])

    def cerrar(self):
        pass


def test_el_seguidor_mantiene_al_trabajador_y_remide_a_los_chicos():
    trabajador = persona(200, 900, 150)
    visita = persona(700, 900, 400)
    modelo = Modelo([[trabajador], [visita, persona(210, 900, 150)]])
    seguidor = seleccion.Seguidor(modelo, refinar_por_debajo_px=300)
    imagen = SimpleNamespace(shape=(ALTO, ANCHO, 3))
    seguidor.estimar(imagen, 0)
    segundo = seguidor.estimar(imagen, 200)
    assert abs(seleccion.centro(segundo)[0] - 210) < 1
    assert seguidor.refinados == 2
