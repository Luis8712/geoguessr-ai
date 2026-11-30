# GeoAI 🌍 — IA que adivina dónde estás en GeoGuessr y explica por qué

Sistema de geolocalización de imágenes inspirado en **PIGEON** (Stanford, CVPR 2024), hecho para
correr en un PC de consumo (probado en una **RTX 2060 Super**). A partir de 4 capturas de Street View
(norte, este, sur y oeste) predice país, región y coordenadas, y muestra las pistas que usó:
idioma de los carteles, nombres de ciudades, bolardos, líneas de la calzada, vegetación, etc.

> 📊 **Resultados medidos:** ver [RESULTADOS.md](RESULTADOS.md) · 📖 **Instalación y uso:** ver [GUIA.md](GUIA.md)

## Cómo funciona

```mermaid
flowchart LR
    A[Extensión de Chrome<br/>gira la cámara y captura 4 vistas] --> B[Servidor local<br/>Flask]
    B --> C[StreetCLIP<br/>embedding de cada vista]
    C --> D[Cabeza de geoceldas<br/>776 zonas, pérdida Haversine]
    D --> E[Afinado por vecinos<br/>192 mil fotos de referencia]
    B --> F[OCR multialfabeto<br/>+ diccionario de ciudades]
    F --> D
    E --> G{Razonador opcional<br/>Ollama / Claude}
    F --> G
    G --> H[Panel: país, región,<br/>coordenadas y pistas]
```

| Pieza | Qué hace |
|---|---|
| **StreetCLIP** | Modelo CLIP preentrenado por los autores de PIGEON para imágenes de calle. Convierte cada vista en un vector. |
| **Geoceldas semánticas** | El mundo dividido en 776 zonas que siguen límites administrativos y densidad de datos (no una cuadrícula). |
| **Pérdida Haversine** | Al entrenar, equivocarse por la zona vecina cuesta poco y por otro continente cuesta mucho (suavizado por distancia, τ = 75 km). |
| **Afinado por vecinos** | Dentro de las zonas más probables, busca las fotos de entrenamiento más parecidas y elige el punto donde se concentran. |
| **OCR + reglas de texto** | Lee carteles en 9 alfabetos y reconoce dominios (`.com.br`), letras propias de cada idioma (ł, ї, ë…), palabras de calle y nombres de ciudades (GeoNames). |
| **Razonador (opcional)** | Un modelo de visión local (Qwen3-VL vía Ollama) recibe las imágenes, los candidatos y pistas por país, y explica la decisión. **Explica pero no manda**: no puede contradecir al texto de los carteles ni sacar al modelo de su top 3 sin confianza alta. |
| **Extensión de Chrome** | Gira la cámara con la API de Street View, oculta la interfaz del juego, captura y muestra el resultado. Usa un patrón de trabajos asíncronos para no chocar con el límite de ~30 s de los service workers de Chrome. |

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
- **Choques de versiones entre `torch` y `torchvision`** en Windows. → Instalación conjunta desde el mismo índice de PyTorch.

## Tecnologías

Python · PyTorch · Hugging Face Transformers · scikit-learn · EasyOCR · Flask · JavaScript (Chrome Extension MV3) · Ollama (Qwen3-VL)

## Uso responsable

Proyecto **educativo**. Está pensado para practicar y para analizar partidas en modo un jugador:
- No se debe usar en partidas contra otras personas (ranked, duelos, torneos): va contra las reglas de GeoGuessr.
- A propósito, **no coloca el pin automáticamente** ni lee la ubicación real desde el juego; solo mira las imágenes.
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
