# Guía de uso de GeoAI

IA inspirada en **PIGEON** (Stanford) que adivina dónde estás en GeoGuessr y
**explica por qué**: idioma, lado de conducción, líneas, señales, postes,
vegetación, suelo, sol, auto de Google, etc.

Cubre **todos los países y territorios con cobertura en GeoGuessr** (135,
incluidos los de cobertura limitada, que quedan marcados; ver `geoai/countries.py`).

```
GeoGuessr ──(extensión: gira a N/E/S/O y captura)──► servidor local
   ▲                                                   │
   │                       StreetCLIP ── zero-shot país → región
   │                           │
   │                           ├── cabeza de geoceldas (pérdida Haversine)  ← entrenas tú
   │                           └── refinamiento por vecinos dentro de la celda
   │                                         │
   │                   candidatos + base de pistas ──► LLM razonador
   └──────────── panel: país, región, coordenadas, pistas, descartados, razonamiento
```

> ⚠️ **Juego limpio:** usar esto en partidas contra otras personas (ranked, duelos,
> torneos) va contra las reglas de GeoGuessr y te pueden banear la cuenta.
> Úsalo en modo un jugador, para practicar o para analizar tus partidas.

---

## 1. Instalación

```powershell
# Windows (PowerShell), dentro de la carpeta geoguessr-ai
pip install torch --index-url https://download.pytorch.org/whl/cu124   # solo si tienes NVIDIA
pip install -r requirements.txt
```

- La primera vez se descarga StreetCLIP (~1,7 GB). Tiene licencia **CC-BY-NC 4.0**: solo para uso no comercial.
- GPU recomendada (NVIDIA con 6 GB o más). En CPU también funciona, pero más lento.

### Quién explica el razonamiento (`--llm`)

| Opción | Costo | Calidad | Requisitos |
|---|---|---|---|
| `--llm none` (por defecto) | Gratis | Sin explicación del LLM (igual muestra las pistas de texto) | Nada |
| `--llm ollama` | Gratis | Buena | [Ollama](https://ollama.com/download) + `ollama pull qwen3-vl:4b-instruct` |
| `--llm claude` | Pago por uso | La mejor | API key en platform.claude.com |

**Ollama (gratis):**
1. Instala Ollama desde ollama.com/download (queda abierto en la bandeja del sistema).
2. `ollama pull qwen3-vl:4b-instruct`  ← ideal para tarjetas de 8 GB
3. `python server.py --llm ollama`

Con 12 GB de VRAM o más, usa el modelo de 8B:
`ollama pull qwen3-vl:8b-instruct` y luego `$env:GEOAI_OLLAMA_MODEL="qwen3-vl:8b-instruct"`.

**Ajustes de velocidad de Ollama** (se ponen antes de `python server.py --llm ollama`, en la misma ventana):

```powershell
$env:GEOAI_OLLAMA_GPU_LAYERS="20"   # capas en la tarjeta: vacío = automático, 0 = todo en CPU, 10/20/30 = repartido
$env:GEOAI_OLLAMA_MAX_SIDE="512"    # tamaño de las fotos para Ollama (más chico = más rápido)
$env:GEOAI_OLLAMA_CTX="8192"        # contexto (no bajar de 8192: con 4 imágenes Ollama rechaza la petición)
$env:GEOAI_OLLAMA_TIMEOUT="180"     # segundos máximos antes de usar solo el modelo entrenado
$env:GEOAI_OLLAMA_THREADS="8"       # hilos de CPU (conviene la cantidad de núcleos físicos de tu procesador)
```

Orden sugerido para probar con una tarjeta de 8 GB:
1. Automático (sin `GEOAI_OLLAMA_GPU_LAYERS`).
2. `28` capas en GPU (casi todo en la tarjeta, deja algo de memoria libre).
3. `20` capas (repartido mitad y mitad).
4. `0` (todo en el procesador; útil solo si la tarjeta está muy llena).

Al iniciar, el servidor muestra la configuración en una línea `[Ollama] ...`. Prueba con distintos
valores de `GEOAI_OLLAMA_GPU_LAYERS` y quédate con el que muestre menos segundos en el panel.
Para volver a lo automático, cierra la ventana de PowerShell y abre una nueva.

**Claude (de pago):** `$env:ANTHROPIC_API_KEY="sk-ant-..."` y luego `python server.py --llm claude`.
Para elegir el modelo: `GEOAI_LLM_MODEL` (por defecto `claude-sonnet-5-5`).

## 2. Uso rápido (sin entrenar nada)

```bash
python cli.py norte.jpg este.jpg sur.jpg oeste.jpg
python cli.py --screen              # captura tu pantalla
python server.py                    # web en http://127.0.0.1:8765 para subir fotos
python server.py --llm none         # sin explicación (no necesita Ollama)
```

Sin entrenar, usa StreetCLIP en zero-shot para elegir el país y, en 18 países
grandes (EE. UU., Brasil, Chile, Argentina, México, Rusia, India, etc.), también la región.

### Lector de texto (OCR) — activado por defecto

Lee los carteles con EasyOCR (alfabetos latino, cirílico, tailandés, coreano, japonés, chino,
árabe, devanagari, bengalí y tamil) y sube los países que coinciden:

- **Dominios y nombres de país** (`.com.br`, "BRASIL") → pista fuerte
- **Escritura** (hangul → Corea, tailandés → Tailandia, cirílico → países cirílicos)
- **Letras propias** (ł → Polonia, ї → Ucrania, ő → Hungría, ã → Brasil/Portugal…)
- **Palabras de calle** (rua, utca, jalan, straße, ulica, -katu…)

Lo que lee aparece en el panel como pistas y en el razonamiento. La primera vez descarga
los modelos de OCR (unos 100 MB por alfabeto). Para desactivarlo: `--no-ocr`.
Para usar solo algunos alfabetos: `$env:GEOAI_OCR_SCRIPTS="latina,cirílica"`.

Además de la imagen completa, hace una segunda lectura de la mitad superior ampliada ×2, donde suelen
estar los carteles chicos o lejanos. Si el análisis se pone lento, cambia el zoom antes de iniciar el servidor:
`$env:GEOAI_OCR_ZOOM="0"` (sin segunda lectura, como antes) o `"3"` (más zoom, más lento).

El razonador (Ollama o Claude) **no puede cambiar el país** si el lector de carteles no encontró texto
que lo respalde. Si cita entre comillas una palabra que el OCR no leyó, o dice que una pista "no es visible",
esa pista aparece como **débil** en el panel.

### Diccionario de ciudades (recomendado, una sola vez)

```powershell
python scripts/descargar_ciudades.py
```

Descarga la lista gratuita de ciudades de GeoNames (más de 5.000 habitantes, licencia CC BY 4.0)
y la guarda en `data/ciudades.json.gz`. Si un cartel dice "LEZHË" o "Shkodër", el lector
de carteles sabe que es Albania aunque no conozca el idioma. Además, el razonador (Ollama o Claude)
**no puede contradecir** una pista fuerte del texto: si los carteles dicen Albania, no puede cambiar a Turquía.

## 3. Extensión de Chrome (juego en vivo)

1. Arranca el servidor: `python server.py --llm ollama --artifacts artifacts_v2`
   (o solo `python server.py` si no entrenaste el modelo v2 ni usas Ollama).
2. En Chrome o Brave abre `chrome://extensions` (o `brave://extensions`), activa **Modo desarrollador** →
   **Cargar descomprimida** → elige la carpeta `extension/`.
3. Entra a una partida en geoguessr.com y pulsa **Alt+G**, el ícono de la extensión o el botón **Analizar** del panel.

La extensión gira la cámara a 0°/90°/180°/270°, oculta la interfaz, hace 4 capturas,
vuelve a dejar la cámara como estaba y muestra el resultado en un panel.
Solo usa la orientación de la cámara, nunca lee la ubicación real del juego.
Si GeoGuessr cambia su código y no logra girar, analiza solo la vista actual (te avisa en el panel).
Puedes cambiar el atajo en `chrome://extensions/shortcuts` y la URL del servidor en las opciones de la extensión.

**Marcar en el mapa:** al terminar, la extensión pone el pin en el punto que eligió la IA y lo avisa en el
panel ("📍 Marcado en el mapa"). Solo lo hace en partidas individuales clásicas (`geoguessr.com/game/...`)
y **nunca aprieta "Adivinar"**: lo revisas y confirmas tú. Se apaga en las opciones de la extensión
(casilla "Marcar la respuesta en el mapa").

**Si algo deja de funcionar:**
- Si moviste la carpeta del proyecto, quita la extensión y vuelve a cargarla desde la carpeta nueva.
- Después de actualizar el código, aprieta ↻ en la extensión y recarga GeoGuessr con F5.
- Si Alt+G no responde, revisa en `chrome://extensions/shortcuts` que el atajo siga puesto
  (al recargar la extensión a veces queda vacío). El botón **Analizar** del panel funciona igual.

## 4. Entrenar tu propio PIGEON (más precisión)

**En Windows: doble clic en `entrenar.bat`** (o ejecútalo en PowerShell con `.\entrenar.bat`).
Hace los 5 pasos de abajo, salta los que ya estén hechos si lo cierras y lo vuelves a abrir,
y al terminar el servidor usa el modelo entrenado solo. Para más precisión, edita
`SHARDS` dentro del .bat (4 → 10 o más).

Se usa **OpenStreetView-5M** (imágenes de calle con coordenadas, país y región).
StreetCLIP queda congelado: solo se entrena una cabeza pequeña, así que basta una GPU normal.

```bash
# a) descargar ~200k imágenes (4 shards) + test
python scripts/download_osv5m.py --shards 4 --out data/osv5m

# b) embeddings (lo más lento: ~30-60 min por shard en una GPU media)
python scripts/embed_dataset.py --data data/osv5m --split train
python scripts/embed_dataset.py --data data/osv5m --split test

# c) geoceldas semánticas (país → región → k-means donde hay mucha densidad)
python scripts/build_geocells.py --min-size 50 --max-size 1500

# d) entrenar con pérdida Haversine (tau = 75 km, como PIGEON)
python scripts/train_head.py --epochs 15 --refine-eval
```

Esto genera `artifacts/head.pt`, `cells.json` e `index.npz`. El servidor y la CLI
los detectan solos y pasan a usar geoceldas + refinamiento por vecinos.
En cada época verás el % de aciertos de país, el % a menos de 25 y de 750 km,
la mediana en km y el puntaje medio de GeoGuessr. Más shards = mejor modelo.

**Dataset propio:** un CSV con columnas `image,lat,lon,country,region` →
`python scripts/embed_dataset.py --csv mis_datos.csv --split train`.

## 4b. Mejoras del paper de PIGEON (opcional, recomendado)

**Doble clic en `mejorar_pigeon.bat`** (unos 30-60 minutos, no descarga nada nuevo). Implementa dos
partes del paper *PIGEON: Predicting Image Geolocations* (Haas et al., CVPR 2024):

1. **Refinamiento jerárquico por clusters (sección 3.5):** agrupa las fotos de cada geocelda en
   "clusters de ubicación" con OPTICS, elige el cluster más parecido entre las 5 mejores celdas y luego
   la foto más parecida dentro de él. La temperatura se calibra con la mitad de las fotos de prueba.
2. **Geoceldas semánticas v2 (sección 3.1):** parte de comunas/condados (admin 2), fusiona las chicas
   sin cruzar región ni país, y divide las grandes con OPTICS + asignación al cluster más cercano (Voronoi).

Tu modelo actual no se borra: el v2 se guarda en `artifacts_v2/`. Al final compara `RESULTADOS.md`
(actual con refinamiento PIGEON) con `RESULTADOS_v2.md`. Si v2 es mejor:

```powershell
python server.py --llm ollama --artifacts artifacts_v2
```

Para volver al afinado original por vecinos: `$env:GEOAI_REFINE="vecinos"` antes de iniciar el servidor.

## 5. Mejorar las pistas

`geoai/clues.py` trae pistas estables de todos los países (idioma, escritura,
conducción, dominio, matrículas y señales conocidas). Las metas finas (bolardos,
postes, generación de cámara, auto de Google) cambian con la cobertura: agrégalas
desde [plonkit.net](https://www.plonkit.net) en `clues_extra.json`:

```json
{ "CL": ["Bolardos ...", "Postes ..."], "BR": ["..."] }
```

## 6. Archivos

| Archivo | Qué hace |
|---|---|
| `geoai/countries.py` | Los 135 países/territorios con coordenadas, conducción y tipo de cobertura |
| `geoai/regions.py` | Regiones de 18 países grandes para el zero-shot |
| `geoai/clues.py` | Base de pistas que recibe el razonador |
| `geoai/backbone.py` | StreetCLIP: embeddings y zero-shot |
| `geoai/geocells.py` | Geoceldas semánticas |
| `geoai/head.py` | Cabeza + pérdida Haversine con suavizado |
| `geoai/refine.py` | Refinamiento por vecinos y por clusters de PIGEON dentro de las mejores celdas |
| `geoai/candidates.py` | Elige primero el país y luego la zona y la región dentro de él |
| `geoai/ocr.py`, `geoai/textclues.py`, `geoai/gazetteer.py` | Lector de carteles, reglas de texto y diccionario de ciudades |
| `geoai/reasoner.py` | LLM que mira las imágenes y explica la adivinanza |
| `geoai/merge.py` | Junta al LLM con el modelo y revisa sus pistas contra lo que leyó el OCR |
| `geoai/pipeline.py` | Une todo |
| `server.py`, `cli.py` | Servidor local / terminal |
| `extension/` | Extensión de Chrome |
| `tests/test_offline.py` | Pruebas sin GPU ni internet |

Opciones: `GEOAI_INCLUDE_LIMITED=0` excluye los países de cobertura limitada.
