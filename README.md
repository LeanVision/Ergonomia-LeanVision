# Ergonomía con visión artificial (prototipo)

Asistente para el **Protocolo de Ergonomía de la Resolución SRT 886/2015**. A
partir de un video del puesto de trabajo, estima la postura del trabajador
(su "esqueleto") y arma un **borrador de evidencias** para las planillas:

- **2.A Levantamiento y descenso de cargas:** cada vez que las manos bajan cerca del piso, si la persona se agachó **con la espalda** (tronco doblado, piernas rectas: técnica a corregir), **con las piernas** (en cuclillas) o de forma **mixta**.
- **2.F Posturas forzadas:** % del tiempo con el tronco, el cuello, los brazos, la muñeca y las rodillas en posturas de riesgo, más el puntaje **REBA** por cuadro.
- **2.E Movimientos repetitivos:** ciclos por minuto, duración del ciclo, % del tiempo en movimiento y un **Nivel de Actividad Manual estimado** (ecuación de Radwin, 2015).
- **2.D Bipedestación:** tiempo de pie, y sobre la jornada completa (ver *Medir la jornada*) la bipedestación continua más larga y la deambulación en metros por hora.

La norma pide que la evaluación la haga un profesional con conocimientos en
ergonomía: el informe trae las mediciones y el espacio para que ese
profesional las revise, complete (carga, fuerza percibida, duración de la
tarea en la jornada) y firme.

## Cómo filmar

- **Cámara de costado al trabajador**, a la altura de la cintura o el pecho, con todo el cuerpo en cuadro. De frente los ángulos salen más chicos de lo que son. La tolerancia está medida (ver *Cuánto error mete la toma*): **hasta 15° de desvío de la perpendicular** el error de tronco se queda por debajo de 2°; a 30° ya son 5°.
- Una sola persona en el puesto (si hay varias se toma la más grande en la imagen, o la que tiene los pies en la zona del puesto con `--zona`).
- Con una **cámara de seguridad** ya instalada, ver *Cámaras de seguridad*.
- Varios ciclos completos de la tarea. Con un celular alcanza.

## Uso

```bash
pip install -r requirements.txt
python -m ergonomia.analizar video.mp4 --puesto "Embalaje línea 2" --carga-kg 8 --agarre regular
```

Deja en `video_ergonomia/`:

- `informe.pdf`: el informe para leer o imprimir (necesita `fpdf2`).
- `informe.md`: el mismo informe en texto.
- `informe.json`: los mismos datos, para procesarlos.
- `angulos.csv`: los ángulos cuadro por cuadro.
- `esqueleto.mp4`, sólo con `--video-esqueleto`: el esqueleto sobre fondo negro, para mostrar el análisis sin mostrar a la persona.
- `superpuesto.mp4`, sólo con `--video-superpuesto`: el video original con el esqueleto, los ángulos, el REBA y la técnica de levantamiento encima. **Muestra a la persona:** usarlo sólo con su consentimiento.

Si hay `ffmpeg` instalado, los videos se guardan en H.264 para que se vean en cualquier navegador o celular.

Opciones útiles: `--lado izq|der` si la detección automática del lado que mira a la cámara falla, `--golpes`, `--un-pie`, `--cuadros-por-segundo`.

### Modelo de pose

- `--modelo yolo` (por defecto): Ultralytics YOLO-pose. Baja los pesos solo la primera vez. No detecta los dedos, así que la muñeca no se mide.
- `--modelo mediapipe --ruta-modelo pose_landmarker_full.task`: MediaPipe Pose Landmarker. Sí mide la muñeca. El archivo se baja de la [página de MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models).

Todo corre local: el video no sale de la máquina y sus cuadros no se guardan.

## Medir la jornada (planilla 2.D)

La 2.D no se puede contestar con un video de unos minutos: pregunta por **dos
horas seguidas** de pie sin poder sentarse, por **tres horas** con deambulación
de menos de **100 m/h**, o por **dos horas** con portación de cargas. Para eso
hay un segundo modo, que queda mirando el puesto todo el turno:

```bash
# Durante el turno (Ctrl-C para cortar):
python -m ergonomia.jornada --fuente rtsp://camara/stream     --puesto "Embalaje linea 2" --ancho-escena 4

# Después, el borrador del día:
python -m ergonomia.jornada --informe --puesto "Embalaje linea 2"     --carga-kg 8 --fecha 2026-10-22
```

Deja en `jornada/<puesto>/<AAAA-MM-DD>.jsonl` **un resumen por minuto**: de
cada cuadro sólo se guarda si la persona estaba de pie y cuánto se movió. Una
jornada de 8 h a 2 cuadros por segundo son 57.600 cuadros pero 480 líneas, y
con eso alcanza para la planilla. No se guarda ni video ni cuadros.

`--informe` escribe al lado el `.md`, el `.json` y el `.pdf` (necesita `fpdf2`,
igual que el informe de `analizar`) con la corrida de bipedestación más larga,
la deambulación de la hora más quieta y las respuestas de los cuatro ítems del
Paso 2. El PDF es para imprimirlo y **adjuntarlo** a la planilla: no reproduce
el formulario oficial ni lleva espacio para las firmas.

Los enunciados del borrador son los del formulario del Anexo I, y termina con
la conclusión que pide la planilla: riesgo tolerable, se presume tolerable, o
hay que hacer una Evaluación de Riesgos.

Cuatro cosas que decide el evaluador y la cámara no puede ver:

- `--hay-silla`: la cámara ve que el trabajador no se sienta, no si **no puede**
  sentarse. Es condición del Paso 1 y de los dos primeros ítems del Paso 2.
- `--carga-kg`: el peso que manipula de forma habitual (ítem 2 del Paso 2).
- `--carga-termica si|no`: temperatura y humedad fuera de los límites
  admisibles (ítem 3). Necesita termohigrómetro.
- `--manifestacion-temprana si|no`: síntomas de las enfermedades del Art. 1°
  (ítem 4). Lo informa el Servicio de Medicina del Trabajo.

Un ítem que no se declaró queda en **sin responder**, nunca en "no": mientras
falte alguno, el borrador no puede presumir que el riesgo sea tolerable.

Y dos detalles de la medición:

- `--modelo-control` y `--control-cada N` encienden el **modo mixto**: el
  modelo principal mide todos los cuadros y un segundo modelo reprocesa uno de
  cada N como control cruzado. El borrador informa cuánto se corrió el tronco
  entre los dos, en promedio y como máximo, y avisa si pasa de 2°, que es
  donde puede cambiar de banda REBA y cambiar lo que se informa. Pensado para
  la IMX500, que mide sin tocar la CPU, con `yolo11n-pose` de control: uno de
  cada cincuenta cuadros es 2 % de carga extra.
- `--ancho-escena` son los metros reales que abarca el ancho de la imagen. Sin
  ese dato no hay metros y la deambulación queda **sin medir**, que es mejor que
  un número inventado: dar los 0 m por buenos haría contestar "0 m/h" y
  disparar el ítem 1 del Paso 2 en cualquier puesto sin calibrar.
- Un minuto que la pose no pudo medir **corta** la bipedestación continua, y lo
  mismo los minutos que falten en el archivo si el proceso estuvo caído: no se
  puede declarar continuo lo que nadie midió.

A 2 cuadros por segundo alcanza: la 2.D habla de horas, no de instantes.

## Elegir el modelo de pose con números

En una Raspberry conviene exportar el modelo a NCNN, pero antes hay que ver si
hace falta y, sobre todo, si los ángulos siguen dando lo mismo. Un modelo más
rápido que corre el tronco cinco grados no sirve: los umbrales de la 2.F están
en 20° y 60°, y los de la 2.A en 30°.

```bash
# Exporta el .pt a NCNN y lo compara contra PyTorch sobre el mismo video:
python -m ergonomia.comparar video.mp4 --pytorch yolo11n-pose.pt --exportar-ncnn

# Con los dos modelos ya en disco, y guardando los números crudos:
python -m ergonomia.comparar video.mp4 --pytorch yolo11n-pose.pt     --ncnn yolo11n-pose_ncnn_model --cuadros 300 --salida comparacion.json
```

Por cada modelo informa milisegundos por cuadro (mediana y p95), cuántos
cuadros sobreviven a los controles de calidad, el pico de memoria y, en Linux,
la temperatura del SoC antes y después — que es el límite real cuando el
proceso queda corriendo todo el turno.

Y contra el primer modelo, que toma como referencia, informa **cuánto se
mueven los ángulos**: mediana, p95 y máximo de la diferencia de tronco, cuello,
brazo y rodilla, más el desplazamiento de los puntos en largos de torso. Si el
p95 del tronco no llega a 2°, el modelo más rápido sale gratis.

Cada modelo vuelve a leer el video en vez de guardar los cuadros en memoria: en
una Pi de 1 GB, trescientos cuadros de 1080p no entran.

## Medir con la Raspberry Pi AI Camera (IMX500)

La IMX500 corre la red de pose **dentro del sensor**, así que los keypoints
salen sin costo de CPU. Es la opción para dejar una Pi midiendo el turno
completo, sobre todo en placas chicas donde no entra un modelo en memoria.

Antes de adoptarla hay que contestar una pregunta: ¿los ángulos que da el
sensor son los mismos que los del modelo de referencia? Para eso la captura
guarda las dos cosas del **mismo cuadro**:

```bash
# En la Pi (necesita python3-picamera2, imx500-models y munkres):
python -m ergonomia.capturar_imx500 --salida captura --segundos 120

# En una PC, con la carpeta copiada:
python -m ergonomia.comparar captura/video.mp4     --pytorch yolo11n-pose.pt --grabada captura/keypoints.jsonl
```

Deja `video.mp4` y `keypoints.jsonl` (una línea por cuadro, con los 17 puntos
COCO o `null` si no vio a nadie). `--grabada` hace que esos keypoints entren a
la comparación como un modelo más, así que el informe dice cuántos grados se
corre el tronco entre el sensor y `yolo11n-pose` sobre el mismo material.

Si el p95 del tronco queda por debajo de 2°, el sensor sirve para todas las
planillas. Si se va a 5° o más, conviene usarlo para la 2.D —que es una
decisión gruesa, de pie o sentado— y dejar la 2.F para el análisis de video.

## Controles de calidad de la toma

El informe empieza con una sección **"Calidad de la toma"** y avisa en
**ATENCIÓN** cuando los resultados no son confiables. Sólo se usan para los
ángulos los cuadros que pasan estos controles:

- **De costado:** de costado los dos hombros se superponen en la imagen; de frente o de espaldas quedan separados. Los cuadros que no están de costado se descartan, porque ahí la flexión de tronco, cuello y brazo sale mal medida. Si quedan menos del 70 %, aviso.
- **Cuerpo entero y a buena distancia:** se descartan primeros planos donde no se ven las piernas (el modelo las inventa) y personas tan lejos que el tronco ocupa menos del 6 % del alto de la imagen.
- **Postura posible:** se descartan esqueletos absurdos, como la cadera por encima de los hombros.
- **Cambios de persona o de toma:** cuenta los saltos bruscos del esqueleto (cortes de cámara, o el modelo que pasa a seguir a otra persona) y avisa si hay alguno.

Los videos que OpenCV no lee (por ejemplo AV1, el formato de muchas descargas
de YouTube) se convierten solos si hay `ffmpeg` instalado.

## Cuánto error mete la toma

El montaje de la cámara importa más que el modelo, y ahora está medido. El
estudio arma un esqueleto 3D con ángulos **conocidos**, lo proyecta como lo
vería una cámara ubicada a tantos grados de la perpendicular, y compara lo que
mide el repo contra la verdad. No necesita cámara, video ni modelo de pose: la
verdad es el esqueleto 3D, así que el error que sale es el del método.

```bash
python -m ergonomia.sensibilidad
python -m ergonomia.sensibilidad --tronco 45 --csv sensibilidad.csv
```

Con el tronco flexionado 60°:

| Azimut | Tronco medido | Error | Separación de hombros | ¿Pasa el control? |
|---|---|---|---|---|
| 0° | 60,0° | 0,0° | 0,00 | sí |
| 10° | 59,2° | 0,8° | 0,14 | sí |
| 15° | 58,5° | 1,5° | 0,21 | sí |
| 20° | 57,6° | **2,4°** | 0,28 | no |
| 25° | 56,3° | 3,7° | 0,36 | no |
| 45° | 48,0° | 12,0° | 0,72 | no |

Dos cosas salen de ahí:

1. **La toma tolera hasta unos 15° de desvío** de la perpendicular. Más allá,
   el error de tronco pasa los 2° y puede mover de banda REBA.
2. **El control de perfil no deja pasar esa banda**: el error cruza los 2° a
   los 20° de azimut y el filtro (separación de hombros > 0,25) rechaza el
   cuadro ahí mismo. Antes estaba en 0,35, que recién rechazaba a los 25-30°
   y dejaba entrar cuadros con error suficiente para cambiar lo que se
   informa. El costo de bajarlo es que se descartan más cuadros casi de
   costado, y con ellos puede bajar el % de perfil del informe.

El segundo barrido mide el otro límite, la distancia. De perfil y con 1,5 px de
ruido de pose, el error promedio de tronco es de 5,3° con el tronco ocupando
20 px, 1,8° con 60 px y 0,5° con 200 px. El control de tamaño del repo exige
6 % del alto de la imagen (unos 65 px en 1080), que cae justo donde el error
promedio baja de 2°.

## Cámaras de seguridad

Una cámara de seguridad no es un celular de costado: está alta, mira hacia
abajo, tiene lente gran angular (a veces ojo de pez), ve a varias personas y a
cada una con pocos píxeles. Sin corregir eso, el tronco medido sale muy mal:
con la cámara a 30° hacia abajo y la persona 2 m corrida hacia el costado del
cuadro, un tronco flexionado 20° se mide con 17° de error.

`--camara-inclinacion` le dice al análisis cuánto mira hacia abajo la cámara.
Con eso cada punto del esqueleto se lleva, a lo largo de su rayo, al plano
sagital de la persona (el plano vertical que mira la cámara), y los ángulos se
miden ahí. No hace falta saber a qué distancia está la persona.

```bash
# La cámara mira 35° hacia abajo, lente de 2,8 mm (unos 100° de campo):
python -m ergonomia.analizar puesto.mp4 --camara-inclinacion 35 --camara-fov 100

# Si no se sabe la inclinación, dos rectas verticales del lugar (una columna,
# el marco de una puerta) en píxeles la calculan solas, con el giro:
python -m ergonomia.analizar puesto.mp4 --camara-fov 100 \
    --verticales "412,80,430,700;1510,60,1488,690"
python -m ergonomia.camara --ancho 1920 --alto 1080 --fov 100 \
    --verticales "412,80,430,700;1510,60,1488,690"   # sólo calcular

# Lente ojo de pez, altura de la cámara (da metros reales en la 2.D), y sólo
# el trabajador que pisa dentro del puesto, remedido si sale chico:
python -m ergonomia.jornada --fuente rtsp://camara/stream --puesto "Embalaje linea 2" \
    --camara-inclinacion 35 \
    --distorsion -0.25 0 --camara-altura 3.2 --zona 0.30,0.40,0.70,1.0 \
    --refinar-chicos 300
```

Sin rectas a mano, la cámara también se calibra sola con la gente que camina
por el lugar: cada persona parada es una vertical (Lv, Zhao y Nevatia, 2006).
Hace falta que pasen al menos 10 personas de cuerpo entero por distintas
partes del cuadro; las agachadas se descartan solas mientras sean minoría.

```bash
python -m ergonomia.camara --fov 100 --video pasillo.mp4
```

**Con una cámara de seguridad conviene `--entrada-pose 1280`.** YOLO achica el
cuadro a 640 px antes de buscar personas, y con eso no ve a las chicas: en el
video de vigilancia de muestra de OpenCV (768×576, personas de unos 80 px)
detectó 16 de unas 120 personas con 640, y 113 con 1280. Es más lento.

`--zona x1,y1,x2,y2` (fracción de la imagen) cuenta sólo a quien tiene los pies
dentro del puesto, y entre cuadros sigue a la misma persona aunque pase al lado
alguien más grande. `--refinar-chicos PX` vuelve a medir con YOLO, sobre un
recorte agrandado, a la persona que mide menos de PX de alto: con menos de
100 px los modelos de pose son muy inciertos (Cormier y otros, WACV 2022).

Con 1920×1080, 100° de campo, persona a 4 m y 1,5 px de ruido de pose, error
promedio del tronco (flexionado 20°), sin corregir → corregido:

| Cámara hacia abajo | Persona al centro | Persona 2 m al costado |
|---|---|---|
| 0° | 1,2° → 1,2° | 2,3° → 1,1° |
| 20° | | 11,8° → 1,1° |
| 30° | 2,0° → 1,3° | 16,7° → 1,2° |
| 40° | 3,9° → 1,6° | 21,7° → 1,4° |
| 50° | 7,1° → 1,9° | 27,3° → 1,7° |
| 60° | 12,3° → 2,1° | 34,2° → 2,3° |

Declarar la inclinación 5° de más deja 2-5° de error, así que conviene medirla
(con `--verticales`) y no estimarla a ojo. Con un ojo de pez fuerte
(`--distorsion -0.25 0`), a 30° y 2 m al costado, el error baja de 13,1° a 1,4°.

**El límite que no se corrige es el giro de la persona.** Con la cámara
mirando hacia abajo, que el trabajador esté unos grados girado respecto del
perfil ya mueve mucho el tronco medido, y la corrección no lo arregla porque
desde una sola imagen no se sabe hacia qué lado giró. Con el tronco a 60°, el
error corregido pasa los 2° a partir de este giro:

| Cámara hacia abajo | 0° | 10° | 20° | 30° | 40° | 50° |
|---|---|---|---|---|---|---|
| Giro tolerado | 23° | 12° | 7,5° | 5° | 3,5° | 2,5° |

Por eso, con la cámara declarada, el control de perfil se vuelve más estricto
cuanto más mira hacia abajo (separación de hombros máxima 0,25 a 0°, 0,13 a
20°, 0,10 a 30°, 0,07 a 50°), y descarta esos cuadros en vez de informarlos
mal. Consecuencia práctica:

- **Hasta unos 30° hacia abajo** la cámara sirve para todo, siempre que vea al
  puesto de costado.
- **Más de 30°** sirve para la 2.D (de pie, deambulación, pausas) y para contar
  ciclos y repeticiones, pero quedarán muy pocos cuadros válidos para la 2.F o
  la 2.A. El informe lo avisa.
- **Más de 60°** (casi encima de la persona) la flexión no se puede medir. Esos
  cuadros se cuentan aparte y el informe lo dice.

Para reproducir las tablas: `python -m ergonomia.sensibilidad`.

**Prueba con video real.** En el video de vigilancia de muestra de OpenCV
(`samples/data/vtest.avi`: cámara alta, gente caminando, 795 cuadros) la
calibración automática dio 9° hacia abajo y 2° de giro (suponiendo 60° de
campo visual), y salió igual con dos tamaños de entrada distintos. Sobre la
gente caminando, que va casi derecha, el tronco medido dio en promedio 5,3°
(mediana -2,9°) sin corregir y 2,7° (mediana -0,3°) corregido y con
`--refinar-chicos`. No es una validación de posturas forzadas: en ese video
nadie se agacha, y falta probarlo en un puesto real.

## Todas las personas, en 3D (`ergonomia.personas`)

Para una cámara de seguridad que ve a varias personas desde cualquier ángulo.
En vez de elegir a un trabajador filmado de costado, sigue a cada persona del
cuadro con su número y mide su postura en 3D, así que vale de frente, de
espaldas o de costado:

```bash
pip install mediapipe   # además de lo de requirements.txt
python -m ergonomia.personas video.mp4 --camara-inclinacion 25 --camara-fov 100 \
    --video-esqueleto --puesto "Depósito, pasillo 3"
```

- **Quién:** YOLO-pose encuentra a todas las personas (con `--entrada-pose 1280`
  por defecto, para ver también a las lejanas) y un seguidor les mantiene el
  número entre cuadros. `--zona` deja sólo a las que pisan dentro de un área.
- **Cómo se mide:** sobre el recorte de cada persona, MediaPipe Pose (`--pose-3d
  full`, o `heavy`, más preciso y tres veces más lento) estima el esqueleto en
  3D. La vertical sale de la cámara declarada (`--camara-*`), así que una
  persona derecha vista desde arriba da tronco 0°. Los ángulos se miden en los
  planos del cuerpo: flexión del tronco, inclinación lateral, giro de hombros
  contra cadera, brazo (con abducción), codo, rodilla y cuello. Una mediana
  móvil de 5 cuadros por persona borra los saltos de un cuadro.
- **Qué suma al REBA que en 2D no se veía:** tronco inclinado de costado más
  de 15° o girado más de 30°, y brazo separado del cuerpo más de 30°.
- **Caminar no es trabajo repetitivo:** los cuadros en que los pies de la
  persona se trasladan más de 0,15 alturas por segundo se marcan como
  caminando (columna `caminando` del CSV) y no cuentan para los movimientos
  repetitivos. Sin eso, el balanceo de los brazos al caminar sumaba +1 de
  actividad al REBA de 18 de las 19 personas de `vtest.avi`; con eso, a 3.
  Levantando cajas (video SAFELIFT) el +1 se mantiene: son 9-13
  levantamientos por minuto.
- **Una persona, un número:** si YOLO da dos cajas para la misma persona (pasa
  al agacharse), se unen antes de seguirla.
- **Qué no se mide:** personas de menos de 60 px de alto (se siguen y se dibujan
  en gris), la muñeca en personas de menos de 200 px (queda neutra), hombro
  elevado y brazo apoyado.
- **Salida:** `informe.pdf`/`.md` con una tabla de todas las personas (tiempo a
  la vista, tiempo medido, REBA máximo y percentil 90, % del tiempo en riesgo
  medio o más, % con el tronco a más de 20°) y el detalle de las 8 de mayor
  riesgo con al menos 10 s medidos; `informe.json`; `personas.csv` con los
  ángulos de cada persona en cada cuadro. Los videos dibujan el cuerpo
  completo: el tronco como un cuadrilátero relleno entre hombros y caderas,
  los dos brazos, las dos piernas y la cabeza, del color del nivel REBA.

**Cuánto se equivoca el 3D.** La profundidad no se mide: el modelo la infiere
por la forma del cuerpo. Contra la medición 2D de una sentadilla filmada de
costado (tronco de -9° a 52°):

| Modelo | Tronco, error medio absoluto | Tronco, percentil 90 | Rodilla, error medio absoluto |
|---|---|---|---|
| full | 3,2° | 7,0° | 10,2° |
| heavy | 3,0° | 6,1° | 6,3° |

La inclinación lateral y el giro, que en esa sentadilla son 0°, dieron 7-9° de
mediana: por eso sus umbrales REBA quedan en 15° y 30°.

**Prueba con video real.** En `vtest.avi` (cámara de vigilancia, gente
caminando de todos lados, 80 s) el análisis de una sola persona de costado
llegaba a medir 4 cuadros de 795. Con este módulo, a 5 cuadros por segundo:
5,5 personas por cuadro en promedio, 5 medidas, 33 personas seguidas y 17 con
más de 10 s medidos. Tardó unos 2 minutos en una CPU común. Sigue faltando
probarlo en un puesto real con posturas forzadas.

## Limitaciones

- Con `ergonomia.analizar`, ángulos en 2D (con una cámara de seguridad, corregidos por su inclinación y lente, pero siguen saliendo de una sola vista): no se miden giros ni inclinaciones laterales, abducción del brazo, hombro elevado ni desvío lateral de la muñeca. Esas partes del REBA no suman. `ergonomia.personas` mide en 3D giros, inclinaciones laterales y abducción.
- El peso de la carga, el agarre y la fuerza percibida (escala de Borg) los informa quien evalúa.
- REBA castiga también las rodillas muy flexionadas, así que un levantamiento correcto en cuclillas puede salir con puntaje alto. Para juzgar la técnica de levantamiento está la sección 2.A.
- Los metros de la 2.D salen del corrido horizontal de la cadera: el movimiento en profundidad no se ve en 2D, así que son un **piso** del recorrido real (salvo con una cámara de seguridad calibrada con `--camara-altura`, que da la posición sobre el piso y cuenta también el movimiento hacia la cámara). Como el Paso 2.1 se dispara con POCA deambulación, el error empuja a marcar riesgo donde puede no haberlo.
- Estar de pie o sentado sale de la orientación del muslo. De frente a la cámara el muslo se acorta en la imagen y la distinción se vuelve dudosa: otra razón para filmar de costado.
- La carga térmica (Paso 2.3 de la 2.D) necesita termohigrómetro.
- Factores que una cámara no mide (vibraciones, confort térmico) quedan fuera.
- Antes de usarlo en una evaluación real hay que **validarlo** contra la evaluación manual de un ergónomo en algunos puestos.

## Privacidad

Filmar trabajadores es tratamiento de datos personales (Ley 25.326) y un
control del empleador (art. 70 de la Ley de Contrato de Trabajo): avisar a
los trabajadores, filmar sólo lo necesario y borrar el video original después
del análisis. El informe, el CSV y el video del esqueleto no contienen
imágenes de la persona; el video superpuesto sí.

## Pruebas

```bash
python -m pytest ergonomia/tests
```

Usan esqueletos sintéticos con ángulos conocidos y un modelo de pose falso,
así que no necesitan bajar pesos.
