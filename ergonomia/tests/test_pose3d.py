"""Ángulos en 3D: valen de frente, de espaldas o de costado."""

import math

import numpy as np
import pytest

from ergonomia.camara import Camara
from ergonomia.pose3d import Cuerpo3D, arriba_en_recorte, calcular_angulos_3d
from ergonomia.reba import Condiciones, calcular_reba

SIN_CARGA = Condiciones()

# Ejes del recorte: x a la derecha, y hacia abajo, z hacia adelante (lejos de
# la cámara). La persona mira a la cámara: su izquierda queda a la derecha.
DE_PIE = {
    "cadera_izq": (0.10, 0.0, 0.0), "cadera_der": (-0.10, 0.0, 0.0),
    "hombro_izq": (0.20, -0.50, 0.0), "hombro_der": (-0.20, -0.50, 0.0),
    "oreja_izq": (0.07, -0.70, 0.0), "oreja_der": (-0.07, -0.70, 0.0),
    "nariz": (0.0, -0.68, -0.10),
    "codo_izq": (0.22, -0.20, 0.0), "codo_der": (-0.22, -0.20, 0.0),
    "muneca_izq": (0.22, 0.05, 0.0), "muneca_der": (-0.22, 0.05, 0.0),
    "indice_izq": (0.22, 0.12, 0.0), "indice_der": (-0.22, 0.12, 0.0),
    "rodilla_izq": (0.10, 0.45, 0.0), "rodilla_der": (-0.10, 0.45, 0.0),
    "tobillo_izq": (0.10, 0.90, 0.0), "tobillo_der": (-0.10, 0.90, 0.0),
    "talon_izq": (0.10, 0.93, 0.03), "talon_der": (-0.10, 0.93, 0.03),
    "pie_izq": (0.10, 0.95, -0.12), "pie_der": (-0.10, 0.95, -0.12),
}
TRONCO_ARRIBA = ("hombro_izq", "hombro_der", "oreja_izq", "oreja_der", "nariz", "codo_izq", "codo_der",
                 "muneca_izq", "muneca_der", "indice_izq", "indice_der")


def cuerpo(puntos=DE_PIE, arriba=(0.0, -1.0, 0.0)):
    return Cuerpo3D(puntos3d={n: np.array(v, dtype=float) for n, v in puntos.items()}, arriba=np.array(arriba))


def rotar(puntos, nombres, eje, grados, centro=(0.0, 0.0, 0.0)):
    """Rota los puntos `nombres` alrededor de `eje` (x, y o z) que pasa por `centro`."""
    t = math.radians(grados)
    c, s = math.cos(t), math.sin(t)
    m = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
         "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
         "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[eje]
    salida = dict(puntos)
    for n in nombres:
        salida[n] = tuple(np.array(m) @ (np.array(puntos[n]) - centro) + centro)
    return salida


def test_de_pie_derecho_da_todo_cerca_de_cero():
    a = calcular_angulos_3d(cuerpo())
    assert a.metodo == "3d"
    assert abs(a.tronco) < 1 and abs(a.tronco_lateral) < 1 and a.tronco_giro < 1
    assert a.rodilla < 1 and a.sentado is False and a.brazo_abducido is False


def test_flexion_de_tronco_hacia_la_camara():
    # Rotar hacia -z (hacia la cámara, que es adelante para quien la mira).
    a = calcular_angulos_3d(cuerpo(rotar(DE_PIE, TRONCO_ARRIBA, "x", 45)))
    assert a.tronco == pytest.approx(45, abs=1)
    assert abs(a.tronco_lateral) < 1


def test_la_misma_postura_de_espaldas_da_lo_mismo():
    agachado = rotar(DE_PIE, TRONCO_ARRIBA, "x", 45)
    de_espaldas = rotar(agachado, list(agachado), "y", 180)
    a = calcular_angulos_3d(cuerpo(de_espaldas))
    assert a.tronco == pytest.approx(45, abs=1)


def test_de_costado_tambien():
    agachado = rotar(DE_PIE, TRONCO_ARRIBA, "x", 30)
    a = calcular_angulos_3d(cuerpo(rotar(agachado, list(agachado), "y", 90)))
    assert a.tronco == pytest.approx(30, abs=1)


def test_inclinacion_lateral_suma_al_reba():
    torcido = rotar(DE_PIE, TRONCO_ARRIBA, "z", 25)
    a = calcular_angulos_3d(cuerpo(torcido))
    assert abs(a.tronco_lateral) == pytest.approx(25, abs=1)
    derecho = calcular_reba(calcular_angulos_3d(cuerpo()), SIN_CARGA)
    assert calcular_reba(a, SIN_CARGA).tronco == derecho.tronco + 1


def test_giro_de_hombros():
    girado = rotar(DE_PIE, TRONCO_ARRIBA, "y", 40)
    assert calcular_angulos_3d(cuerpo(girado)).tronco_giro == pytest.approx(40, abs=1)


def test_lados_cambiados_no_inventan_giro():
    cambiado = {n.replace("_izq", "_TMP").replace("_der", "_izq").replace("_TMP", "_der"): v
                for n, v in DE_PIE.items()}
    a = calcular_angulos_3d(cuerpo(cambiado))
    assert a.tronco_giro < 1 and abs(a.tronco) < 1


def test_brazo_separado_al_costado():
    p = dict(DE_PIE, codo_izq=(0.50, -0.50, 0.0), muneca_izq=(0.75, -0.50, 0.0), indice_izq=(0.82, -0.50, 0.0))
    a = calcular_angulos_3d(cuerpo(p))
    assert a.brazo == pytest.approx(90, abs=1) and a.brazo_abducido is True and a.lado == "izq"
    sin = calcular_reba(calcular_angulos_3d(cuerpo(dict(DE_PIE, codo_izq=(0.20, -0.50, -0.30),
                                                        muneca_izq=(0.20, -0.50, -0.55),
                                                        indice_izq=(0.20, -0.50, -0.62)))), SIN_CARGA)
    assert calcular_reba(a, SIN_CARGA).brazo == sin.brazo + 1


def test_brazo_hacia_adelante_no_es_abduccion():
    p = dict(DE_PIE, codo_izq=(0.20, -0.50, -0.30), muneca_izq=(0.20, -0.50, -0.55), indice_izq=(0.20, -0.50, -0.62))
    a = calcular_angulos_3d(cuerpo(p))
    assert a.brazo == pytest.approx(90, abs=1) and a.brazo_abducido is False


def test_camara_mirando_hacia_abajo():
    camara = Camara(inclinacion=30)
    arriba = arriba_en_recorte(camara, 500, 500, 1000, 1000)
    assert arriba == pytest.approx([0.0, -math.cos(math.radians(30)), -math.sin(math.radians(30))], abs=1e-6)
    # Una persona derecha vista desde arriba: en los ejes del recorte se ve
    # inclinada, pero con la vertical correcta el tronco da 0.
    inclinada = rotar(DE_PIE, list(DE_PIE), "x", 30)
    assert abs(calcular_angulos_3d(cuerpo(inclinada, arriba)).tronco) < 1
