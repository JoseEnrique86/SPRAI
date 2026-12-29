# SPRAI

**Seakeeping prediction with AI.** Comportamiento en la mar de buques monocasco convencionales con redes neuronales artificiales.

Las redes predicen los coeficientes hidrodinámicos (masa añadida, amortiguamiento y fuerzas de excitación), con y sin velocidad de avance. A partir de ellos el programa calcula RAOs, espectros de respuesta, movimientos, aceleraciones, magnitud subjetiva (SM) e índice de mareo (MSI).

**Los pesos de las redes no se distribuyen con el programa.** Son privados y se leen de la carpeta que elija el usuario.

## Uso

1. **Inicio y Redes:** presenta el programa y permite elegir las redes. Elige la carpeta con los ficheros `.h5`. El programa indica cuáles son correctos, cuáles faltan y cuáles no encajan.
2. **Buque y mar:** cada fila de la tabla es un buque; también se importan de un CSV como `input_example.csv`. *Parámetros de cálculo* define la mar, el punto de cálculo y los sucesos (embarque de agua, slamming y emersión de la hélice) del buque seleccionado, cada uno con las coordenadas X, Y, Z del punto que se estudia, y el modelo 3D muestra sus parámetros: se gira arrastrando y se acerca con la rueda, y los botones *Proa, Popa, Babor, Estribor, Planta* y *Fondo* lo giran hasta una vista paralela a los ejes. *Añadir buque* y *Editar buque* piden sus datos, permiten estimar los que no se conozcan y los comparan con el rango de entrenamiento de las redes antes de usarlos; los valores fuera de rango también quedan marcados en la tabla. Después, pulsa *Calcular*.
3. **Resultados:** una ventana para los 6 movimientos, otra para las fuerzas y otras para la masa añadida y el amortiguamiento, siempre de 6 en 6. Doble clic en una gráfica la amplía. *Guardar resultados* crea una carpeta nueva con los formatos elegidos y un `case.npz`, que se puede volver a abrir.

4. **Ayuda:** guía rápida, avisos frecuentes, ejes y contacto. También se abre con F1.

El programa se abre a pantalla completa y en inglés. El botón de la parte inferior izquierda lo cambia a español, y el idioma elegido se recuerda.

El ejecutable de Windows se genera en GitHub Actions (*Windows executable*, archivo `SPRAI-windows`). Se descomprime y se abre `SPRAI.exe`; no hace falta instalar Python.

Con Python:

```
pip install -r requirements.txt
python main.py                                                        # interfaz
python main.py --weights CARPETA --input input.csv --output CARPETA    # sin interfaz
```

## Datos estimados

En una fase preliminar bastan L, B, T y Cb (o el tipo de buque) y la altura del centro de gravedad ZG. El resto se puede estimar con la casilla *Estimar*, o dejando vacía su celda en la tabla o en el CSV. Los valores estimados se ven en cursiva azul. Un mensaje avisa de que son aproximados al introducirlos, en *Buque y mar* y en los resultados, y la ayuda muestra las fórmulas.

| Dato | Fórmula | Origen | Error medio |
| --- | --- | --- | --- |
| Cb | Media de los buques del mismo tipo | Apéndice A de 2025 | |
| Cf | 0,739 + 0,314·Cb − 0,0224·L/B | Regresión con los 60 buques base | 0,04 |
| Cm | 0,983 − 2,018·(1 − Cb)^3,5 | Regresión con 34 buques base, forma de la fórmula de la HSVA | 0,05 |
| CC | 0,668 + 0,306·Cb/Cf | Regresión con 28 buques | 0,05 |
| Xb | 0,487·L | Media de los 60 buques base | 0,03·L |
| Zb | T·[(2,5 − Cb/Cf)/3 − 1] | Morrish | 0,01·T con Cf real |
| XG | Xb | Buque sin trimado | |
| GMT | (0,1216·Cf − 0,041)·B²/(T·Cb) + Zb − ZG | Inercia de D'Arcangelo | 0,004·L con Cf real |
| GML | (0,35·Cf² − 0,405·Cf + 0,146)·L²/(T·Cb) + Zb − ZG | Inercia de D'Arcangelo | 4 % con Cf real |

Los coeficientes se limitan al rango de entrenamiento. `python tools/fit_coefficients.py` repite las regresiones. Sus datos se han leído de las figuras 1 y 3 de Romero-Tello et al. (2025), y se han comprobado con los buques de evaluación del mismo artículo.

## Formatos de salida

| Formato | Ficheros |
| --- | --- |
| CSV | Coeficientes, fuerzas, RAOs, espectros y comportamiento |
| WAMIT | `.1`, `.3`, `.4` y `.hst`, adimensionales con ULEN = 1 |
| HydroStar | `RAO.DAT` y listado de coeficientes, en el formato de texto para ARIANE |

Las carpetas `WAMIT` y `HydroStar` incluyen un `README.txt` con ejes, unidades y fases. WAMIT no contempla la velocidad de avance: con Fn > 0 hay un juego de ficheros por rumbo, con el periodo de encuentro. Sin interfaz se eligen con `--formats csv,wamit,hydrostar`.

## Cambiar las redes

| Cambio | Qué hacer |
| --- | --- |
| Pesos, número de capas o neuronas, activación | Sustituir el `.h5` por otro con el mismo nombre |
| Nombre, entradas, orden de entradas o salidas | Pulsar *Crear redes.json* y editarlo en la carpeta de pesos |

Las redes se guardan con `model.save("nombre.h5")` de Keras. Se admiten capas densas, BatchNormalization y Dropout, con activación sigmoide, ReLU, tanh o lineal. No hace falta TensorFlow.

### Rango de entrenamiento

El programa avisa cuando un buque queda fuera de estos rangos, pero permite calcularlo. Se cambian en `limites`, dentro de `redes.json`.

| Parámetro | Rango | Origen |
| --- | --- | --- |
| `L/B`, `B/T` | 1,5 a 8 y 1 a 5,5 | Variaciones de los buques base (Romero-Tello et al. 2022 y 2025) |
| `Cb`, `Cf`, `Cm` | 0,331 a 0,891; 0,625 a 0,946; 0,475 a 0,995 | Tabla 2 de 2022 |
| `Xb/L`, `Zb/T` | 0,391 a 0,554 y -0,485 a -0,276 | Tabla 2 de 2022 |
| `CC` | 0,70 a 0,99 | Tabla 10 de 2025 |
| `Fn` | 0, o de 0,025 a 0,30 | Tabla 10 de 2025 |

Entradas disponibles en `redes.json`: `B/L`, `T/L`, `Cb`, `Cf`, `Cm`, `CC`, `Xb/L`, `Zb/T`, `Fn`, `we` (frecuencia de encuentro) y `w` (frecuencia de la ola), estas dos para el buque de eslora unidad. Las salidas son `a11`…`a66`, `b11`…`b66` y las cargas, como `fx_cos@30`. Una salida `-` se ignora.

Cada resultado guarda en `report.json` la huella SHA-256 de los ficheros usados, para saber con qué redes se calculó.

## Convenios

- Las coordenadas X se miden desde popa, las Y desde crujía, positivas a babor, y las Z desde la flotación, positivas hacia arriba.
- En los sucesos, la Z del punto da su altura sobre el agua: positiva (francobordo) para el embarque de agua y negativa (calado o inmersión) para el slamming y la hélice. El slamming cuenta los impactos con velocidad relativa mayor que la de Ochi, 0,093·√(g·L), que se calcula con la eslora.
- Rumbo 180° es mar de proa y 0° mar de popa.
- Las frecuencias de `common.py` corresponden a un buque de eslora unidad. A escala real se escala la longitud de onda con la eslora.
- Con velocidad de avance, la ecuación del movimiento, las velocidades y las aceleraciones usan la frecuencia de encuentro.
- Una frecuencia de encuentro menor que 1 rad/s (eslora unidad) no es válida. Se marca como 9999,9 y no interviene en ningún resultado. El programa avisa si por ello se pierde más del 5 % de la energía del oleaje.
- `Mod`: 1 Pierson-Moskowitz, 2 JONSWAP. `Dir`: dirección principal en grados, o -1 sin dispersión.
- Las matrices y fuerzas guardadas se refieren a la sección media, en crujía y en la flotación.

## Ficheros

| Fichero | Contenido |
| --- | --- |
| `common.py` | Constantes, datos del buque y resultados |
| `predict.py` | Lectura de las redes y coeficientes hidrodinámicos, con y sin velocidad |
| `seakeeping.py` | RAOs, espectros y magnitudes de comportamiento |
| `estimate.py` | Estimación de los datos que no se conocen |
| `save.py` | Guardado y reapertura de resultados |
| `gui.py`, `style.py` | Interfaz y su aspecto |
| `drawing.py` | Modelo 3D del buque con sus parámetros |
| `logo.py` | Logo del programa e icono del ejecutable |
| `lang.py` | Textos en inglés y español |
| `main.py` | Arranque |
| `tools/fit_coefficients.py` | Datos y regresiones de `estimate.py` |
| `tools/random_weights.py` | Crea redes con pesos aleatorios, solo para probar el programa |

Pruebas: `python -m pytest`.
