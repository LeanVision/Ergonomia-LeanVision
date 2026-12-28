"""Análisis de todas las personas de una cámara de seguridad."""

import cv2
import numpy as np

from ergonomia import personas
from ergonomia.esqueleto import Angulos, Esqueleto
from ergonomia.pose3d import Cuerpo3D
from ergonomia.reba import Condiciones, calcular_reba
from ergonomia.tests.test_pose3d import DE_PIE, TRONCO_ARRIBA, rotar


def test_el_rastreador_sigue_a_cada_una():
    r = personas.Rastreador(cuadros_perdida=5)
    a, b = (100, 100, 150, 250), (400, 100, 450, 250)
    assert r.asignar([a, b], 0) == [1, 2]
    # Se mueven un poco y llegan en otro orden.
    assert r.asignar([(405, 102, 455, 252), (104, 100, 154, 250)], 1) == [2, 1]
    # Una nueva lejos de las dos.
    assert r.asignar([(700, 100, 750, 250)], 2) == [3]


def test_el_rastreador_olvida_a_quien_se_fue():
    r = personas.Rastreador(cuadros_perdida=2)
    r.asignar([(100, 100, 150, 250)], 0)
    assert r.asignar([(100, 100, 150, 250)], 10) == [2]


def test_el_suavizado_borra_un_cuadro_suelto():
    serie = [Angulos(tronco=10.0, metodo="3d") for _ in range(7)]
    serie[3] = Angulos(tronco=80.0, metodo="3d")
    serie.insert(5, None)
    suave = personas.suavizar(serie)
    assert suave[3].tronco == 10.0
    assert suave[5] is None
    assert all(a.tronco == 10.0 for a in suave if a is not None)


def _obs(k, tronco, x=100):
    return personas.Observacion(k, (x, 100, x + 60, 300), {}, Angulos(tronco=tronco, cuello=5, brazo=10,
                                antebrazo=80, muneca=5, rodilla=5, sentado=False, metodo="3d"), (0.5, 0.5))


def test_informe_con_una_tabla_y_el_detalle_de_quien_alcanza():
    fps = 5.0
    tiempos = [k / fps for k in range(100)]
    grupo = {1: [_obs(k, 50.0) for k in range(100)],  # 20 s agachada
             2: [_obs(k, 5.0, 400) for k in range(20)]}  # 4 s caminando
    texto, datos = personas.informe_personas(grupo, tiempos, fps, Condiciones(), {"Video": "x.mp4"})
    assert "| #1 |" in texto and "| #2 |" in texto
    assert "## Persona #1" in texto and "## Persona #2" not in texto
    assert "en 3D, desde cualquier lado" in texto
    assert "de costado a la cámara" not in texto.lower()
    assert datos["personas"][0]["persona"] == 1
    assert texto.count("Evaluó y firma") == 1


def test_dibuja_el_cuerpo_completo():
    lienzo = np.zeros((400, 400, 3), np.uint8)
    puntos = {n: (200 + 300 * v[0], 150 + 250 * v[1], 0.9) for n, v in DE_PIE.items()}
    obs = personas.Observacion(0, (130, 0, 270, 400), puntos, Angulos(tronco=60.0, cuello=25, brazo=50,
                               antebrazo=40, muneca=20, rodilla=10, metodo="3d"))
    personas.dibujar_persona(lienzo, obs, 7, calcular_reba(obs.angulos, Condiciones()))
    # Tronco relleno entre hombros y caderas, y piernas de los dos lados.
    assert lienzo[150 - 60, 200].any()
    assert lienzo[int(150 + 250 * 0.7), int(200 + 300 * 0.10)].any()
    assert lienzo[int(150 + 250 * 0.7), int(200 - 300 * 0.10)].any()


class _Detector:
    def estimar_todos(self, cuadro, tiempo_ms):
        puntos = {"tobillo_izq": (110, 290, 0.9), "tobillo_der": (130, 290, 0.9),
                  "cadera_izq": (110, 200, 0.9), "cadera_der": (130, 200, 0.9)}
        return [Esqueleto(dict(puntos), caja=(90, 100, 150, 300)),
                Esqueleto({n: (x + 300, y, c) for n, (x, y, c) in puntos.items()}, caja=(390, 100, 450, 300)),
                Esqueleto({}, caja=(600, 280, 610, 300))]  # chica y lejos: sólo se sigue


class _Pose3D:
    def medir(self, cuadro, caja, camara=None):
        agachado = caja[0] < 300
        p = rotar(DE_PIE, TRONCO_ARRIBA, "x", 50 if agachado else 0)
        return Cuerpo3D({n: (caja[0], caja[1], 0.9) for n in p}, {n: np.array(v) for n, v in p.items()})


def test_mide_a_todas_y_deja_los_videos(tmp_path):
    ruta = tmp_path / "v.mp4"
    escritor = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    for _ in range(30):
        escritor.write(np.full((360, 640, 3), 80, np.uint8))
    escritor.release()
    grupo, tiempos, fps, _ = personas.analizar_personas(str(ruta), _Detector(), _Pose3D(), None, 5.0)
    assert len(grupo) == 3 and len(tiempos) == 15
    agachada, parada, chica = (grupo[n] for n in (1, 2, 3))
    assert all(abs(o.angulos.tronco - 50) < 1 for o in agachada)
    assert all(abs(o.angulos.tronco) < 1 for o in parada)
    assert all(o.angulos is None for o in chica)
    salida = tmp_path / "s.mp4"
    personas.guardar_videos(str(ruta), grupo, tiempos, fps, Condiciones(), str(salida), None)
    assert salida.exists() and salida.stat().st_size > 0


def _esqueleto(dx: float, dy: float, caja) -> "Esqueleto":
    from ergonomia.esqueleto import Esqueleto

    base = {"nariz": (100, 50), "hombro_izq": (90, 100), "hombro_der": (110, 100),
            "cadera_izq": (92, 200), "cadera_der": (108, 200), "rodilla_izq": (92, 280),
            "rodilla_der": (108, 280)}
    return Esqueleto({k: (x + dx, y + dy, 0.9) for k, (x, y) in base.items()}, caja=caja)


def test_quitar_repetidas_une_dos_cajas_de_la_misma_persona():
    from ergonomia.personas import quitar_repetidas

    entera = _esqueleto(0, 0, (60, 30, 140, 360))
    sin_piernas = _esqueleto(5, 4, (55, 20, 145, 250))
    sin_piernas.puntos.pop("rodilla_izq")
    quedan = quitar_repetidas([sin_piernas, entera])
    assert len(quedan) == 1
    assert quedan[0].caja == (55, 20, 145, 360)
    assert "rodilla_izq" in quedan[0].puntos


def test_quitar_repetidas_deja_a_dos_personas_pegadas():
    from ergonomia.personas import quitar_repetidas

    una = _esqueleto(0, 0, (60, 30, 140, 360))
    otra = _esqueleto(60, 0, (120, 30, 200, 360))
    assert len(quitar_repetidas([una, otra])) == 2


def test_marcar_caminando_separa_caminar_de_trabajar_en_el_lugar():
    from ergonomia.personas import Observacion, marcar_caminando

    fps = 5.0
    caminando = [Observacion(k, (100 + 20 * k, 100, 160 + 20 * k, 300)) for k in range(10)]
    for o in caminando:
        o.pies = ((o.caja[0] + o.caja[2]) / 2, o.caja[3])
    marcar_caminando(caminando, fps)
    assert all(o.caminando for o in caminando)

    # Agacharse achica la caja, pero los tobillos quedan en el lugar.
    agachado = [Observacion(k, (100, 100 + (80 if k % 4 >= 2 else 0), 160, 300)) for k in range(10)]
    for o in agachado:
        o.pies = (130.0 + (k := o.indice) % 2, 300.0)
    marcar_caminando(agachado, fps)
    assert not any(o.caminando for o in agachado)


def test_caminar_no_cuenta_como_movimiento_repetitivo():
    from ergonomia.esqueleto import Angulos
    from ergonomia.informe import Cuadro, armar_informe

    fps = 5.0
    cuadros = []
    for k in range(300):  # 60 s balanceando el brazo cada 2 s
        brazo = 40.0 if (k // 5) % 2 else 0.0
        a = Angulos(tronco=5.0, cuello=5.0, brazo=brazo, antebrazo=brazo + 20, muneca=None, rodilla=5.0,
                    metodo="3d")
        cuadros.append(Cuadro(k / fps, a, caminando=True))
    from ergonomia.reba import Condiciones

    SIN_CARGA = Condiciones()
    inf = armar_informe(cuadros, fps, SIN_CARGA)
    assert inf["reba"]["actividad_sumada"] == 0
    quieto = [Cuadro(c.tiempo_s, c.angulos) for c in cuadros]
    assert armar_informe(quieto, fps, SIN_CARGA)["reba"]["actividad_sumada"] == 1
