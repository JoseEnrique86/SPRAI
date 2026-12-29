"""Texts of the program. They are written in English in the code; ES has the Spanish ones."""

LANGUAGES = {"en": "English", "es": "Español"}
_current = "en"


def set_language(code):
    global _current
    _current = code if code in LANGUAGES else "en"


def language():
    return _current


def tr(text, **values):
    """Text in the current language, with its {values}."""
    text = ES.get(text, text) if _current == "es" else text
    return text.format(**values) if values else text


def message(m):
    """Text of a stored message: [text, values], or a plain text of an old case."""
    return m if isinstance(m, str) else tr(m[0], **m[1])


ES = {
    "There are no ships to compute.": "No hay ningún buque que calcular.",
    "{n} columns were expected and there are {m}. The order is: {names}":
        "Se esperaban {n} columnas y hay {m}. El orden es: {names}",
    "Ship {n}: ": "Buque {n}: ",
    "a number is missing in {names}": "falta un valor numérico en {names}",
    "{name} must be greater than zero.": "{name} debe ser mayor que cero.",
    "Fn and Hs cannot be negative.": "Fn y Hs no pueden ser negativos.",
    "Mod must be 1 (Pierson-Moskowitz) or 2 (JONSWAP).": "Mod debe ser 1 (Pierson-Moskowitz) o 2 (JONSWAP).",
    "Ship {n}: {name} = {value:.3g} is outside the training range ({low:g} to {high:g}).":
        "Buque {n}: {name} = {value:.3g} está fuera del rango de entrenamiento ({low:g} a {high:g}).",
    "Ship {n}: Xb is negative. It is measured from the stern, not from midship.":
        "Buque {n}: Xb es negativo. Se mide desde popa, no desde la sección media.",
    "The ship file does not exist: {path}": "No existe el fichero de buques: {path}",
    "The ship file has no data.": "El fichero de buques no contiene datos.",
    "Ship {n}: {m} columns were expected and there are {k}.": "Buque {n}: se esperaban {m} columnas y hay {k}.",
    "Ship {n}: there is a value that is not a number ({error}).":
        "Buque {n}: hay un valor que no es un número ({error}).",
    "{file}: it is not a valid .h5 file.": "{file}: no es un fichero .h5 válido.",
    "it only has the weights, without the architecture. Save it with model.save('name.h5').":
        "contiene solo los pesos, sin la arquitectura. Guárdalo con model.save('nombre.h5').",
    "type of model not supported ({kind}).": "tipo de modelo no admitido ({kind}).",
    "layer {layer} does not fit the previous one.": "la capa {layer} no encaja con la anterior.",
    "it starts with a BatchNormalization layer, which is not supported.":
        "empieza por una capa BatchNormalization, que no está admitida.",
    "layer {layer} uses a variant of ReLU that is not supported.":
        "la capa {layer} usa una variante de ReLU no admitida.",
    "layer {layer} is of type {kind}, which is not supported.":
        "la capa {layer} es de tipo {kind}, que no está admitido.",
    "it has no dense layers.": "no contiene ninguna capa densa.",
    "the layers are not a simple chain.": "las capas no forman una cadena simple.",
    "activation function {name} is not supported.": "la función de activación {name} no está admitida.",
    "{config}: the group (grupo) of {file} must be fn0 or fn.": "{config}: el grupo de {file} debe ser fn0 o fn.",
    "{config}: unknown names in {file}: {names}": "{config}: nombres desconocidos en {file}: {names}",
    "{config} does not have the expected format ({error!r}).":
        "{config} no tiene el formato esperado ({error!r}).",
    "The weights folder does not exist: {folder}": "No existe la carpeta de pesos: {folder}",
    "correct": "correcta",
    "missing": "falta",
    "not valid": "no válida",
    "{n} inputs, {m} outputs": "{n} entradas, {m} salidas",
    "{file}: it has {a} inputs and {b} outputs, and {c} and {d} were expected.":
        "{file}: tiene {a} entradas y {b} salidas, y se esperaban {c} y {d}.",
    "{n} networks are missing for {case}: {names}": "Faltan {n} redes para {case}: {names}",
    "No network of {case} computes: {names}": "Ninguna red de {case} calcula: {names}",
    "Ship {n}: {bad} of {total} points have an encounter frequency that is not valid (marked as {mark:g}).":
        "Buque {n}: {bad} de {total} puntos tienen una frecuencia de encuentro no válida (marcada como {mark:g}).",
    "The equation of motion has no solution for these data. Check the ship and the networks.":
        "La ecuación del movimiento no tiene solución para estos datos. Revisa el buque y las redes.",
    "Ship {n}: only part of the wave energy is integrated at these headings, and the motions are below the real ones: {headings}.":
        "Buque {n}: en estos rumbos solo se integra parte de la energía del oleaje, y los movimientos quedan por debajo de lo real: {headings}.",
    "Deck wetness": "Embarque de agua",
    "freeboard": "francobordo",
    "Slamming": "Slamming",
    "draught": "calado",
    "Propeller emergence": "Emersión de la hélice",
    "immersion": "inmersión",
    """Reference point of matrices, loads and RAOs: midship, centreline and waterline.
Phase of the incident wave measured at that same point. Heading: 180 = head seas, 0 = following seas.
Water of density {rho:g} kg/m3, gravity {g:g} m/s2, infinite depth.
Points with an encounter frequency that is not valid (9999.9) {invalid}.
""": """Punto de referencia de matrices, fuerzas y RAOs: sección media, crujía y flotación.
Fase de la ola incidente medida en ese mismo punto. Rumbo: 180 = mar de proa, 0 = mar de popa.
Agua de densidad {rho:g} kg/m3, gravedad {g:g} m/s2, profundidad infinita.
Los puntos con frecuencia de encuentro no válida (9999,9) {invalid}.
""",
    """
Axes: x forward, y to port, z upwards. Time dependence exp(+iwt).
ULEN = 1 m.
  .1    PER I J A(I,J) B(I,J)          A/rho, B/(rho w)
  .3    PER BETA I MOD PHA RE IM       F/(rho g)
  .4    PER BETA I MOD PHA RE IM       m/m and rad/m
  .hst  I J C(I,J)                     C/(rho g), including the weight
PER is the period in seconds. Without speed it is the period of the wave.

WAMIT does not consider forward speed. With Fn > 0 there is a set of files for each heading, and PER
is the encounter period. Wave frequency and encounter frequency [rad/s]:
""": """
Ejes: x hacia proa, y hacia babor, z hacia arriba. Dependencia temporal exp(+iwt).
ULEN = 1 m.
  .1    PER I J A(I,J) B(I,J)          A/rho, B/(rho w)
  .3    PER BETA I MOD PHA RE IM       F/(rho g)
  .4    PER BETA I MOD PHA RE IM       m/m y rad/m
  .hst  I J C(I,J)                     C/(rho g), con el peso incluido
PER es el periodo en segundos. Sin velocidad es el de la ola.

WAMIT no contempla la velocidad de avance. Con Fn > 0 se escribe un juego de ficheros por rumbo, y PER
es el periodo de encuentro. Correspondencia entre la frecuencia de la ola y la de encuentro [rad/s]:
""",
    """
HydroStar text format "pour ARIANE".
RAO.DAT: x forward, y to starboard, z downwards. Translations in m/m and rotations in degrees/m. The
  phase, in degrees, is the lead relative to the wave trough. WFR is the wave frequency [rad/s].
_coefficients.out: x forward, y to port, z upwards. SI units. The phase of the loads, in degrees, is
  the lead relative to the wave crest. With Fn > 0 there is a file for each heading.
Wave frequency and encounter frequency [rad/s] of the ships with speed:
""": """
Formato de texto "pour ARIANE" de HydroStar.
RAO.DAT: x hacia proa, y hacia estribor, z hacia abajo. Traslaciones en m/m y giros en grados/m. La fase,
  en grados, es el adelanto respecto al valle de la ola. WFR es la frecuencia de la ola [rad/s].
_coefficients.out: x hacia proa, y hacia babor, z hacia arriba. Unidades del SI. La fase de las fuerzas,
  en grados, es el adelanto respecto a la cresta de la ola. Con Fn > 0 hay un fichero por rumbo.
Frecuencia de la ola y de encuentro [rad/s] de los buques con velocidad:
""",
    "are not written": "no se escriben",
    "have zeros in RAO.DAT and are not written in the .out":
        "aparecen con ceros en RAO.DAT y no se escriben en el .out",
    "Ship {n}": "Buque {n}",
    "wave": "ola",
    "deg": "grados",
    "Unknown format: {names}. The available ones are: {formats}":
        "Formato desconocido: {names}. Los admitidos son: {formats}",
    "{file} is not a case saved by SPRAI.": "{file} no es un caso guardado por SPRAI.",
    "Warning:": "Aviso:",
    "Results saved in": "Resultados guardados en",
    "Length at the waterline [m]": "Eslora en la flotación [m]",
    "Breadth at the waterline [m]": "Manga en la flotación [m]",
    "Draught [m]": "Calado [m]",
    "Block coefficient": "Coeficiente de bloque",
    "Waterplane coefficient": "Coeficiente de la flotación",
    "Midship section coefficient": "Coeficiente de la maestra",
    "Centreline plane coefficient": "Coeficiente del plano de crujía",
    "Centre of buoyancy, X from the stern [m]": "Centro de carena, X desde popa [m]",
    "Centre of buoyancy, Z from the waterline [m]": "Centro de carena, Z desde la flotación [m]",
    "Centre of gravity, X from the stern [m]": "Centro de gravedad, X desde popa [m]",
    "Centre of gravity, Y [m]": "Centro de gravedad, Y [m]",
    "Centre of gravity, Z from the waterline [m]": "Centro de gravedad, Z desde la flotación [m]",
    "Transverse metacentric height [m]": "Altura metacéntrica transversal [m]",
    "Longitudinal metacentric height [m]": "Altura metacéntrica longitudinal [m]",
    "Froude number (0 = no speed)": "Número de Froude (0 = parado)",
    "Heading (not used: the seven headings are computed)": "Rumbo (no se usa: se calculan los siete)",
    "Spectrum: 1 Pierson-Moskowitz, 2 JONSWAP": "Espectro: 1 Pierson-Moskowitz, 2 JONSWAP",
    "Main wave direction [°] (-1 = no spreading)": "Dirección principal del oleaje [°] (-1 = sin dispersión)",
    "Peak period [s]": "Periodo de pico [s]",
    "Significant wave height [m]": "Altura significativa [m]",
    "Calculation point, X from the stern [m]": "Punto de cálculo, X desde popa [m]",
    "Calculation point, Y [m]": "Punto de cálculo, Y [m]",
    "Calculation point, Z from the waterline [m]": "Punto de cálculo, Z desde la flotación [m]",
    "Surge": "Avance (surge)",
    "Sway": "Desvío (sway)",
    "Heave": "Arfada (heave)",
    "Roll": "Balance (roll)",
    "Pitch": "Cabeceo (pitch)",
    "Yaw": "Guiñada (yaw)",
    "Force X": "Fuerza X",
    "Force Y": "Fuerza Y",
    "Force Z": "Fuerza Z",
    "Moment X": "Momento X",
    "Moment Y": "Momento Y",
    "Moment Z": "Momento Z",
    "CSV (SPRAI tables)": "CSV (tablas de SPRAI)",
    "WAMIT (.1, .3, .4 and .hst)": "WAMIT (.1, .3, .4 y .hst)",
    "HydroStar (text for ARIANE)": "HydroStar (texto para ARIANE)",
    "The 6 motions": "Los 6 movimientos",
    "The 3 forces and the 3 moments": "Las 3 fuerzas y los 3 momentos",
    "Rows {a} and {b}: {x} and {y}": "Filas {a} y {b}: {x} y {y}",
    "RAO": "RAO",
    "RAO phase": "Fase de la RAO",
    "Response spectrum": "Espectro de respuesta",
    "Wave spectrum": "Espectro de oleaje",
    "Excitation loads": "Fuerzas de excitación",
    "Phase of the loads": "Fase de las fuerzas",
    "Added mass": "Masa añadida",
    "Damping": "Amortiguamiento",
    "Motions": "Movimientos",
    "Waves": "Oleaje",
    "Significant motion": "Movimiento significativo",
    "Maximum motion in 3 h": "Movimiento máximo en 3 h",
    "RMS acceleration": "Aceleración RMS",
    "Subjective magnitude (SM)": "Magnitud subjetiva (SM)",
    "Motion sickness incidence (MSI) after 2 h": "Índice de mareo (MSI) a las 2 h",
    "probability": "probabilidad",
    "events": "sucesos",
    "Wave energy considered": "Energía del oleaje considerada",
    "Quantity": "Magnitud",
    "Unit": "Unidad",
    "Networks": "Redes",
    "Ship and sea": "Buque y mar",
    "Results": "Resultados",
    "Unexpected error:": "Error inesperado:",
    "Folder with the weights of the networks (.h5). To improve the prediction, replace the files or choose another folder.":
        "Carpeta con los pesos de las redes (.h5). Para mejorar el cálculo, sustituye los ficheros o elige otra carpeta.",
    "Local or network path": "Ruta local o de red",
    "Choose folder…": "Elegir carpeta…",
    "Check": "Comprobar",
    "Create redes.json": "Crear redes.json",
    "No folder has been chosen yet.": "Todavía no hay ninguna carpeta elegida.",
    "Use": "Uso",
    "File": "Fichero",
    "State": "Estado",
    "Detail": "Detalle",
    "Weights folder": "Carpeta de pesos",
    "The folder cannot be used.": "La carpeta no se puede usar.",
    "{case}: {n} of {m} networks correct": "{case}: {n} de {m} redes correctas",
    "(it cannot compute)": "(no se puede calcular)",
    "Choose the weights folder first.": "Elige antes la carpeta de pesos.",
    "The folder already has a redes.json. It has not been changed.":
        "La carpeta ya tiene un redes.json. No se ha cambiado.",
    "redes.json has been created with the current configuration. Edit it only if the names, the inputs or the outputs change.":
        "Se ha creado redes.json con la configuración actual. Edítalo solo si cambian los nombres, las entradas o las salidas.",
    "Add ship": "Añadir buque",
    "Remove ship": "Quitar buque",
    "Import CSV…": "Importar CSV…",
    "Save CSV…": "Guardar CSV…",
    "Compute": "Calcular",
    "Sea": "Mar",
    "Spectrum": "Espectro",
    "Direction [°]": "Dirección [°]",
    "The same sea for all the ships": "La misma mar para todos los buques",
    "Calculation point of ship {n}": "Punto de cálculo del buque {n}",
    "Events of ship {n}": "Sucesos del buque {n}",
    "Ship {n}: {name} is not a number.": "Buque {n}: {name} no es un número.",
    "Ship file": "Fichero de buques",
    "Save ships": "Guardar buques",
    "Ship": "Buque",
    "Components": "Componentes",
    "Headings (180° = head seas)": "Rumbos (180° = mar de proa)",
    "Show the data in a table": "Ver los datos en tabla",
    "Double click on a plot to enlarge it or to return to the six.":
        "Doble clic en una gráfica para ampliarla o volver a las seis.",
    "Save results…": "Guardar resultados…",
    "Open saved case…": "Abrir caso guardado…",
    "There are no results yet. Compute a case or open a saved one.":
        "Todavía no hay resultados. Calcula un caso o abre uno guardado.",
    "Seakeeping data": "Comportamiento",
    "Computed on {date}, without warnings.": "Calculado el {date}, sin avisos.",
    "Wave frequency [rad/s]": "Frecuencia de la ola [rad/s]",
    "Heading": "Rumbo",
    "Save results": "Guardar resultados",
    "Formats to save:": "Formatos que se guardan:",
    "case.npz is always saved too, to open the case again in SPRAI.":
        "Siempre se guarda además case.npz, para volver a abrir el cálculo en SPRAI.",
    "Cancel": "Cancelar",
    "There are no results to save yet.": "Todavía no hay resultados que guardar.",
    "Folder where the results will be saved": "Carpeta donde guardar los resultados",
    "Saved case": "Caso guardado",
    "SPRAI case": "Caso de SPRAI",
    "180° head seas": "180° mar de proa",
    "0° following seas": "0° mar de popa",
    "Centre of buoyancy": "Centro de carena",
    "Centre of gravity": "Centro de gravedad",
    "Metacentre": "Metacentro",
    "Calculation point": "Punto de cálculo",
    "{event}: Z must be positive, the point is above the waterline.":
        "{event}: Z debe ser positiva, el punto está por encima de la flotación.",
    "{event}: Z must be negative, the point is below the waterline.":
        "{event}: Z debe ser negativa, el punto está por debajo de la flotación.",
    "From the stern, positive forward": "Desde popa, positiva hacia proa",
    "From the centreline, positive to port": "Desde crujía, positiva hacia babor",
    "From the waterline, positive upwards.": "Desde la flotación, positiva hacia arriba.",
    "It is the freeboard at that point.": "Es el francobordo en ese punto.",
    "The {height} at that point, with negative sign.": "Corresponde a: {height} en ese punto, con signo negativo.",
    "Ship {n}, {event}: a coordinate is missing (X, Y or Z).": "Buque {n}, {event}: falta una coordenada (X, Y o Z).",
    "Home and Networks": "Inicio y Redes",
    "SPRAI predicts how a conventional monohull ship behaves in waves, with or without forward speed. Neural networks trained with a boundary element code (BEM) give the hydrodynamic coefficients from the main dimensions of the ship, and the program solves its motions in seconds. Its networks are read from your folder: better networks, better engine.":
        "SPRAI predice cómo se comporta en olas un buque monocasco convencional, con o sin velocidad de avance. Unas redes neuronales entrenadas con un código de elementos de contorno (BEM) dan los coeficientes hidrodinámicos a partir de las dimensiones principales del buque, y el programa resuelve sus movimientos en segundos. Las redes se leen de tu carpeta: si mejoras las redes, mejoras el motor de cálculo.",
    "Hydrodynamics": "Hidrodinámica",
    "Added mass, damping and wave loads at 7 headings": "Masa añadida, amortiguamiento y fuerzas de ola en 7 rumbos",
    "RAOs of the 6 motions at any point of the ship": "RAOs de los 6 movimientos en cualquier punto del buque",
    "Behaviour at sea": "Comportamiento en la mar",
    "Accelerations, motion sickness, deck wetness, slamming and propeller emergence":
        "Aceleraciones, mareo, embarque de agua, slamming y emersión de la hélice",
    "Plots, tables and files for WAMIT, HydroStar and CSV": "Gráficas, tablas y ficheros WAMIT, HydroStar y CSV",
    "Add ship…": "Añadir buque…",
    "0 or {range}": "0 o {range}",
    "Training range of the networks": "Rango de entrenamiento de las redes",
    "Training range, ship {n}": "Rango de entrenamiento, buque {n}",
    "A value is missing or is not valid.": "Falta un valor o no es válido.",
    "Outside the range used to train the networks: {names}. The prediction may not be reliable.":
        "Fuera del rango con el que se entrenaron las redes: {names}. La predicción puede no ser fiable.",
    "The ship is within the range used to train the networks.":
        "El buque está dentro del rango con el que se entrenaron las redes.",
    "{name} = {value:.3g}, training range {low:g} to {high:g}": "{name} = {value:.3g}, rango de entrenamiento de {low:g} a {high:g}",
    "⚠ Outside the training range: ship {list}": "⚠ Fuera del rango de entrenamiento: buque {list}",
    "✓ All the ships are within the training range": "✓ Todos los buques están dentro del rango de entrenamiento",
    "Seakeeping prediction with AI": "Predicción del comportamiento en la mar con IA",
    "Define the ships, the sea and the points to study.": "Define los buques, la mar y los puntos que se estudian.",
    "Motions, hydrodynamic coefficients and behaviour at sea.":
        "Movimientos, coeficientes hidrodinámicos y comportamiento en la mar.",
    "Continue anyway": "Continuar de todos modos",
    "Save changes": "Guardar cambios",
    "Edit ship": "Editar buque",
    "Edit ship…": "Editar buque…",
    "Ship data": "Datos del buque",
    "Ship type": "Tipo de buque",
    "Choose a type to estimate Cb": "Elige un tipo para estimar Cb",
    "Estimate": "Estimar",
    "Estimate all": "Estimar todo",
    "Estimated:": "Estimado:",
    "Estimate everything that can be obtained from L, B, T, Cb and ZG":
        "Estimar todo lo que se puede obtener de L, B, T, Cb y ZG",
    "Leave it empty to estimate it:": "Déjalo vacío para estimarlo:",
    "GMT is not positive: the ship is not stable. Check ZG.": "GMT no es positiva: el buque no es estable. Revisa ZG.",
    "Ship {n}: GMT is not positive ({value:.3g} m). The ship is not stable and its roll has no meaning. Check ZG.":
        "Buque {n}: GMT no es positiva ({value:.3g} m). El buque no es estable y su balance no tiene sentido. Revisa ZG.",
    "Bulk carrier": "Granelero",
    "Cargo vessel": "Carguero",
    "Container ship": "Portacontenedores",
    "Cruise ship": "Crucero",
    "Frigate or patrol vessel": "Fragata o patrullero",
    "LNG carrier": "Metanero (GNL)",
    "Ro-Ro": "Ro-Ro",
    "Supply vessel": "Buque de suministro",
    "Tanker": "Petrolero",
    "Trawler": "Arrastrero",
    "Tug": "Remolcador",
    "Yacht": "Yate",
    "Help": "Ayuda",
    "How to use SPRAI in five steps. F1 opens this page.":
        "Cómo usar SPRAI en cinco pasos. F1 abre esta página.",
    "Quick guide": "Guía rápida",
    "Choose the networks": "Elige las redes",
    "In Home and Networks, choose the folder with the .h5 files. The table says which ones are correct, missing or not valid.":
        "En Inicio y Redes, elige la carpeta con los ficheros .h5. La tabla indica cuáles son correctos, cuáles faltan y cuáles no son válidos.",
    "Define the ships": "Define los buques",
    "In Ship and sea, add a ship or edit the one that is there. Write L, B, T, Cb and ZG, and mark Estimate in what you do not know. The program says if the ship is within the training range.":
        "En Buque y mar, añade un buque o edita el que aparece. Escribe L, B, T, Cb y ZG, y marca Estimar en lo que no conozcas. El programa indica si el buque está dentro del rango de entrenamiento.",
    "Define the sea and the points": "Define la mar y los puntos",
    "Choose the spectrum, its direction (-1 = no spreading), Hs and Tp. The motions are given at the calculation point. The events (deck wetness, slamming and propeller emergence) are optional.":
        "Elige el espectro, su dirección (-1 = sin dispersión), Hs y Tp. Los movimientos se dan en el punto de cálculo. Los sucesos (embarque de agua, slamming y emersión de la hélice) son opcionales.",
    "Press Compute. All the ships of the table are computed, and the results open.":
        "Pulsa Calcular. Se calculan todos los buques de la tabla y se abren los resultados.",
    "Study and save the results": "Estudia y guarda los resultados",
    "Choose the ship, the quantity and the components. A double click enlarges a plot. Save results writes files for CSV, WAMIT or HydroStar, and case.npz, which SPRAI can open again.":
        "Elige el buque, la magnitud y los componentes. Un doble clic amplía una gráfica. Guardar resultados escribe ficheros CSV, WAMIT o HydroStar, y case.npz, que SPRAI puede volver a abrir.",
    "Frequent messages": "Avisos frecuentes",
    "Outside the training range": "Fuera del rango de entrenamiento",
    "The ship can be computed, but the prediction may not be reliable.":
        "El buque se puede calcular, pero la predicción puede no ser fiable.",
    "Encounter frequency that is not valid (9999.9)": "Frecuencia de encuentro no válida (9999.9)",
    "Those points are left out of the results.": "Esos puntos no intervienen en los resultados.",
    "Only part of the wave energy is integrated": "Solo se integra parte de la energía del oleaje",
    "The motions at those headings are below the real ones.":
        "Los movimientos en esos rumbos quedan por debajo de los reales.",
    "GMT is not positive": "GMT no es positiva",
    "The ship is not stable. Check ZG, or write the real GMT.":
        "El buque no es estable. Revisa ZG o escribe la GMT real.",
    "Missing networks": "Faltan redes",
    "The files must have the expected names. If yours are different, press Create redes.json and write them there.":
        "Los ficheros deben tener los nombres esperados. Si los tuyos son distintos, pulsa Crear redes.json y escríbelos ahí.",
    "Contact": "Contacto",
    "Axes and signs": "Ejes y signos",
    "From the waterline, positive upwards. In the events, Z is positive for deck wetness and negative for slamming and the propeller.":
        "Desde la flotación, positiva hacia arriba. En los sucesos, Z es positiva para el embarque de agua y negativa para el slamming y la hélice.",
    "180° head seas, 90° waves towards port, 0° following seas":
        "180° mar de proa, 90° olas hacia babor, 0° mar de popa",
    "Data estimated with formulas": "Datos estimados con fórmulas",
    "See the formulas": "Ver las fórmulas",
    "They are indicative": "Son orientativos",
    "They are approximate, for a preliminary stage, and the results depend on them. Write the real values when you know them, above all GMT, which has a great effect on roll.":
        "Son aproximados, para una fase preliminar, y los resultados dependen de ellos. Escribe los valores reales cuando los conozcas, sobre todo GMT, que influye mucho en el balance.",
    "If you do not know a value, empty its cell and it will be estimated with a formula.":
        "Si no conoces un valor, vacía su celda y se estimará con una fórmula.",
    "Ship {n}: data estimated with formulas: {names}. They are approximate, and the results depend on them.":
        "Buque {n}: datos estimados con fórmulas: {names}. Son aproximados, y los resultados dependen de ellos.",
    "Mean of the training ships of the same type": "Media de los buques de entrenamiento del mismo tipo",
    "regression": "regresión",
    "mean of the training ships": "media de los buques de entrenamiento",
    "ship without trim": "buque sin trimado",
    "mean error": "error medio",
    "Drag to turn, wheel to zoom, double click for the 3D view. Illustrative hull, generated from the coefficients.":
        "Arrastra para girar, rueda para acercar, doble clic para la vista 3D. Casco orientativo, según los coeficientes.",
    "<b>Ship {ships}: data estimated with formulas</b> (in blue italics). They are approximate, and the results depend on them.":
        "<b>Buque {ships}: datos estimados con fórmulas</b> (en cursiva azul). Son aproximados, y los resultados dependen de ellos.",
    "3D": "3D",
    "Bow": "Proa",
    "Stern": "Popa",
    "Port": "Babor",
    "Starboard": "Estribor",
    "Top": "Planta",
    "Bottom": "Fondo",
    "Perspective": "Perspectiva",
    "Plane YZ, seen from the bow": "Plano YZ, visto desde proa",
    "Plane YZ, seen from the stern": "Plano YZ, visto desde popa",
    "Plane XZ, seen from port": "Plano XZ, visto desde babor",
    "Plane XZ, seen from starboard": "Plano XZ, visto desde estribor",
    "Plane XY, seen from above": "Plano XY, visto desde arriba",
    "Plane XY, seen from below": "Plano XY, visto desde abajo",
}
