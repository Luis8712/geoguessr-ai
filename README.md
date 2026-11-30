# GeoAI 🌍 — IA que adivina dónde estás en GeoGuessr y explica por qué

Sistema de geolocalización de imágenes inspirado en **PIGEON** (Stanford, CVPR 2024), hecho para
correr en un PC de consumo. A partir de 4 capturas de Street View
(norte, este, sur y oeste) predice país, región y coordenadas, y muestra las pistas que usó:
idioma de los carteles, nombres de ciudades, bolardos, líneas de la calzada, vegetación, etc.

> 📊 **Resultados medidos:** [RESULTADOS.md](RESULTADOS.md) (v1) y [RESULTADOS_v2.md](RESULTADOS_v2.md) (v2) · 📖 **Instalación y uso:** ver [GUIA.md](GUIA.md)

## Resultados

Evaluado con 41.445 fotos de OpenStreetView-5M que el modelo nunca vio al entrenar
(comparación de métodos sobre 1.500 de ellas):

| Versión | Distancia mediana | Ciudad (< 25 km) | Región (< 200 km) | País correcto | Puntaje GeoGuessr promedio |
|---|---|---|---|---|---|
| v1 + vecinos | 419 km | 7,9% | 30,7% | 70,1% | 3.246 / 5.000 |
| v1 + refinamiento PIGEON | 391 km | 10,1% | 34,3% | 70,1% | 3.271 / 5.000 |
| **v2 (geoceldas semánticas) + refinamiento PIGEON** | **377 km** | 9,7% | **34,7%** | 69,3% | **3.284 / 5.000** |

Estas cifras son solo del modelo visual: no incluyen el lector de carteles ni el razonador, que suman
cuando hay texto o pistas visibles.

### En partidas reales de GeoGuessr

Sistema completo (modelo v2 + lector de carteles + razonador con Ollama), con la extensión en el navegador:

| Mapa | Puntaje promedio por partida (5 rondas) | Mejor partida |
|---|---|---|
| *World* (oficial) | **≈ 20.000 / 25.000** | 22.803 / 25.000 (última ronda a 7 km de Zaragoza) |

En mapas de la comunidad que reparten los países de forma más pareja o que se juegan leyendo
carteles con precisión (por ejemplo *A Pinpointable World*), el puntaje es más bajo: el modelo usa los
nombres de ciudades para elegir el país, pero todavía no para mover el pin hacia ellas.

## Cómo funciona

```mermaid
flowchart LR
    A[Extensión de Chrome<br/>gira la cámara y captura 4 vistas] --> B[Servidor local<br/>Flask]
    B --> C[StreetCLIP<br/>embedding de cada vista]
    C --> D[Cabeza de geoceldas<br/>1928 zonas v2, pérdida Haversine]
    D --> E[Refinamiento jerárquico<br/>clusters OPTICS, como PIGEON]
    B --> F[OCR multialfabeto<br/>+ diccionario de ciudades]
    F --> D
    E --> G{Razonador opcional<br/>Ollama / Claude}
    F --> G
    G --> H[Panel: país, región,<br/>coordenadas y pistas]
```

| Pieza | Qué hace |
|---|---|
| **StreetCLIP** | Modelo CLIP preentrenado por los autores de PIGEON para imágenes de calle. Convierte cada vista en un vector. |
| **Geoceldas semánticas** | El mundo dividido en zonas que siguen límites administrativos y densidad de datos (no una cuadrícula). La versión v2 replica la sección 3.1 de PIGEON: comunas/condados (admin 2) fusionadas sin cruzar regiones, y zonas densas divididas con OPTICS + Voronoi. |
| **Pérdida Haversine** | Al entrenar, equivocarse por la zona vecina cuesta poco y por otro continente cuesta mucho (suavizado por distancia, τ = 75 km). |
| **Refinamiento jerárquico** | Implementación de la sección 3.5 de PIGEON: las fotos de cada zona se agrupan en clusters de ubicación (OPTICS); se elige el cluster más parecido entre las 5 mejores zonas (softmax con temperatura calibrada × probabilidad de la zona) y luego la foto más parecida dentro de él. |
| **OCR + reglas de texto** | Lee carteles en 9 alfabetos y reconoce dominios (`.com.br`), letras propias de cada idioma (ł, ї, ë…), palabras de calle y nombres de ciudades (GeoNames). Hace una segunda pasada con la mitad superior ampliada ×2 para leer carteles chicos o lejanos. |
| **Razonador (opcional)** | Un modelo de visión local (Qwen3-VL vía Ollama) recibe las imágenes, los candidatos y pistas por país, y explica la decisión. **Explica pero no manda**: no puede cambiar el país sin texto leído por el OCR que lo respalde, ni contradecir una pista fuerte de los carteles. Si cita texto que el OCR no vio, o admite que una pista no se ve en la foto, esa pista baja a "débil". |
| **Extensión de Chrome** | Gira la cámara con la API de Street View, oculta la interfaz del juego, captura y muestra el resultado. Usa un patrón de trabajos asíncronos para no chocar con el límite de ~30 s de los service workers de Chrome. En partidas individuales puede poner el pin en el punto elegido (como el bot del paper), pero la respuesta la confirma el jugador. |

## Problemas que encontré y cómo los resolví

- **Fotos con nieve terminaban en la Antártida.** El modelo trataba a todos los países como igual de probables.
  → Agregué un *prior* de frecuencia de cobertura por país y un ensamble de varias frases por país.
- **Brasil al 56% pero adivinaba Madagascar.** Al repartir la probabilidad entre las 27 regiones de Brasil,
  cada región quedaba por debajo de un país sin regiones. → Primero se elige el país y luego la región dentro de él.
- **El OCR leía la interfaz del juego** (reloj, puntajes, "GEOGUESSR", nombre del mapa). → Filtro con similitud
  difusa y el título de la pestaña.
- **El razonador confundió un cartel albanés ("LAÇ / LEZHË") con turco.** → Diccionario de ciudades de GeoNames,
  la "ë" como pista fuerte del albanés y una regla: el LLM no puede contradecir una pista fuerte del texto.
- **La extensión se quedaba "Analizando…" con Ollama.** Chrome apaga el service worker si una petición tarda más de
  ~30 s. → El servidor responde al instante con un id de trabajo y la extensión consulta el estado cada 2 s.
- **Estados Unidos al 60% pero adivinaba Canadá.** Se elegía la geocelda más probable, y una sola zona de Ontario
  le ganaba a las muchas zonas de EE. UU. → Primero se suma la probabilidad por país y después se elige la zona.
- **Ronda en Italia adivinada como Francia.** El OCR no leía un cartel chico ("NOVARA") y el razonador inventó
  texto francés ("Aquitaine", "Nantes"). → Segunda pasada del OCR con zoom; las citas que el OCR no confirma
  bajan a "débil", y el razonador no puede cambiar el país sin texto que lo respalde. Además, la región mostrada
  ahora sale de la zona donde cae el punto final (antes podía decir una región y marcar otra).
- **El razonador usaba pistas que no veía** ("matrículas azules… no visible directamente, pero compatible con
  el modelo"). → Una pista que el propio modelo reconoce como no vista baja automáticamente a "débil".
- **Choques de versiones entre `torch` y `torchvision`** en Windows. → Instalación conjunta desde el mismo índice de PyTorch.

## Tecnologías

Python · PyTorch · Hugging Face Transformers · scikit-learn · EasyOCR · Flask · JavaScript (Chrome Extension MV3) · Ollama (Qwen3-VL)

## Uso responsable

Proyecto **educativo**. Está pensado para practicar y para analizar partidas en modo un jugador:
- No se debe usar en partidas contra otras personas (ranked, duelos, torneos): va contra las reglas de GeoGuessr.
- Nunca lee la ubicación real desde el juego: solo mira las imágenes.
- El marcado automático del pin (opcional, se apaga en las opciones de la extensión) solo funciona en partidas
  individuales clásicas: en duelos, battle royale, competitivo, desafíos y partidas con amigos no marca nada.
  Nunca aprieta "Adivinar": el jugador revisa y confirma.
- La geolocalización de fotos puede usarse para invadir la privacidad de personas. Este proyecto se limita a
  imágenes de Street View públicas dentro del juego.

## Créditos y licencias

- **StreetCLIP / PIGEON:** Haas, Skreta, Alberti y Finn, *PIGEON: Predicting Image Geolocations* (CVPR 2024).
  El modelo [geolocal/StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) tiene licencia **CC BY-NC 4.0**
  (solo uso no comercial).
- **Datos de entrenamiento:** [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m) (sujeto a su licencia).
  Las fotos y el modelo entrenado no se incluyen en este repositorio; se regeneran con `entrenar.bat`.
- **Ciudades:** [GeoNames](https://www.geonames.org/) (CC BY 4.0), descargadas con `scripts/descargar_ciudades.py`.
- **Pistas por país:** inspiradas en guías de la comunidad como [Plonk It](https://www.plonkit.net/).
  Las pistas detalladas que uso localmente no se publican aquí, porque ese contenido es de su comunidad.
