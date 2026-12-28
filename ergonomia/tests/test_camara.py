"""Cámara fija: corrección de inclinación, perspectiva y lente."""

import math

import pytest

from ergonomia import camara as cam
from ergonomia import sensibilidad as s
from ergonomia.esqueleto import calcular_angulos, medir_cuadro
from ergonomia.informe import de_perfil

ANCHO, ALTO = s.ANCHO_CCTV, s.ALTO_CCTV


def tronco_medido(camara, inclinacion, tronco=20.0, lateral=0.0, azimut=0.0, k1=0.0):
    real = cam.Camara(inclinacion=inclinacion, fov=s.FOV_CCTV, k1=k1)
    e = s.proyectar_cctv(s.esqueleto_3d(tronco=tronco), real, lateral=lateral, azimut=azimut)
    medible = e if camara is None else camara.rectificar(e, ANCHO, ALTO)
    return calcular_angulos(medible, "der").tronco


@pytest.mark.parametrize("inclinacion", [0, 20, 40, 55])
@pytest.mark.parametrize("lateral", [0.0, 2.0])
def test_la_correccion_recupera_el_angulo_sin_ruido(inclinacion, lateral):
    camara = cam.Camara(inclinacion=inclinacion, fov=s.FOV_CCTV)
    assert abs(tronco_medido(camara, inclinacion, lateral=lateral) - 20.0) < 0.3


def test_sin_corregir_una_camara_alta_se_equivoca_mucho():
    # Es el problema que resuelve el módulo: 30° hacia abajo y la persona en
    # el costado del cuadro.
    assert abs(tronco_medido(None, 30, lateral=2.0) - 20.0) > 10.0


def test_la_distorsion_ida_y_vuelta():
    camara = cam.Camara(inclinacion=0, fov=100, k1=-0.25, k2=0.05)
    for u, v in ((100, 80), (960, 540), (1800, 1000), (300, 900)):
        xu, yu = camara._normalizado(u, v, ANCHO, ALTO)
        u2, v2 = camara.distorsionar(xu, yu, ANCHO, ALTO)
        assert abs(u2 - u) < 0.05 and abs(v2 - v) < 0.05


def test_corrige_tambien_la_lente_ojo_de_pez():
    camara = cam.Camara(inclinacion=30, fov=s.FOV_CCTV, k1=-0.25)
    assert abs(tronco_medido(camara, 30, lateral=2.0, k1=-0.25) - 20.0) < 0.5


def test_calibra_la_inclinacion_con_dos_verticales():
    real = cam.Camara(inclinacion=35, giro=4, fov=90)
    segmentos = []
    for x in (-1.5, 1.2):
        a = real.proyectar((x, 5.0, -3.0), ANCHO, ALTO)
        b = real.proyectar((x, 5.0, -1.0), ANCHO, ALTO)
        segmentos.append((*a, *b))
    inclinacion, giro = cam.orientacion_por_verticales(cam.Camara(0, fov=90), segmentos, ANCHO, ALTO)
    assert abs(inclinacion - 35) < 0.1
    assert abs(giro - 4) < 0.1


def test_una_camara_cenital_no_mide_flexion():
    camara = cam.Camara(inclinacion=75, fov=s.FOV_CCTV)
    e = s.proyectar_cctv(s.esqueleto_3d(tronco=20.0), camara)
    assert camara.rectificar(e, ANCHO, ALTO) is None
    medida = medir_cuadro(e, ALTO, ANCHO, "der", camara)
    assert medida.vista_cenital and medida.angulos is None


def test_el_control_de_perfil_se_ajusta_a_la_inclinacion():
    # Con la cámara alta, un giro chico ya mueve el tronco medido; el control
    # tiene que rechazar el cuadro antes de que el error pase los 2°.
    for fila in s.barrido_de_giro():
        camara = cam.Camara(inclinacion=fila["inclinacion"], fov=s.FOV_CCTV)
        e = s.proyectar_cctv(s.esqueleto_3d(tronco=60.0), camara, azimut=fila["giro_limite"])
        angulos = calcular_angulos(camara.rectificar(e, ANCHO, ALTO), "der")
        assert not de_perfil(angulos), fila


def test_separacion_maxima_baja_con_la_inclinacion():
    valores = [cam.separacion_maxima(d) for d in (0, 15, 30, 45, 60)]
    assert valores == sorted(valores, reverse=True)
    assert valores[0] == 0.25


def test_posicion_en_el_piso_con_la_altura():
    camara = cam.Camara(inclinacion=30, fov=s.FOV_CCTV,
                        altura_m=s.ALTURA_CADERA + 4.0 * math.tan(math.radians(30)))
    e = s.proyectar_cctv(s.esqueleto_3d(), camara, lateral=1.0)
    x, y = camara.posicion_en_piso(e, ANCHO, ALTO)
    assert abs(x - 1.0) < 0.2 and abs(y - 4.0) < 0.3


def test_el_informe_avisa_si_la_camara_mira_muy_abajo():
    from ergonomia.informe import Cuadro, armar_informe, informe_markdown
    from ergonomia.reba import Condiciones

    camara = cam.Camara(inclinacion=45, fov=s.FOV_CCTV)
    cuadros = []
    for i in range(200):
        e = s.proyectar_cctv(s.esqueleto_3d(tronco=20.0), camara)
        medida = medir_cuadro(e, ALTO, ANCHO, "der", camara)
        cuadros.append(Cuadro(i / 5.0, medida.angulos, medida.centro, medida.cuerpo_entero,
                              medida.piso, medida.vista_cenital))
    cuadros.append(Cuadro(40.0, None, vista_cenital=True))
    inf = armar_informe(cuadros, 5.0, Condiciones())
    assert inf["calidad"]["cuadros_vista_cenital"] == 1
    assert 40 < inf["calidad"]["depresion_camara"] < 50
    texto = informe_markdown(inf)
    assert "hacia abajo" in texto and "casi desde arriba" in texto


def test_la_deambulacion_cuenta_el_movimiento_hacia_la_camara():
    from ergonomia.bipedestacion import resumir_minuto
    from types import SimpleNamespace

    from ergonomia.informe import Cuadro

    de_pie = SimpleNamespace(sentado=False)
    # Camina 3 m alejándose de la cámara: en la imagen casi no se mueve de
    # costado, así que sin posición en el piso no sumaba metros.
    cuadros = [Cuadro(i * 0.5, de_pie, (0.5, 0.6), True, (0.0, 4.0 + i * 0.3)) for i in range(11)]
    minuto = resumir_minuto(0.0, cuadros, 2.0)
    assert minuto.con_escala
    assert abs(minuto.metros - 3.0) < 0.05


def test_calibra_sola_con_la_gente_que_camina():
    import random

    real = cam.Camara(inclinacion=28, giro=-3, fov=s.FOV_CCTV)
    azar = random.Random(1)
    esqueletos = []
    for i in range(60):
        # Una de cada cinco personas está agachada: el ajuste no la tiene que seguir.
        tronco = 50.0 if i % 5 == 0 else azar.uniform(-4, 4)
        e = s.proyectar_cctv(s.esqueleto_3d(tronco=tronco), real, distancia=azar.uniform(3, 9),
                             lateral=azar.uniform(-4, 4), azimut=azar.uniform(-60, 60),
                             ruido_px=1.0, semilla=i)
        esqueletos.append(e)
    inclinacion, giro, n = cam.orientacion_por_personas(cam.Camara(0, fov=s.FOV_CCTV),
                                                        esqueletos, ANCHO, ALTO)
    assert n == 60
    assert abs(inclinacion - 28) < 1.5
    assert abs(giro + 3) < 1.5
