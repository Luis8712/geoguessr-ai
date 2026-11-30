# Resultados de GeoAI

Evaluado el 30-11-2026 con **41.445 fotos de prueba** de OpenStreetView-5M que el modelo nunca vio al entrenar (entrenado con 192.327 fotos y 776 geoceldas).

## Precisión general (centro de la geocelda)

| Métrica | Resultado |
|---|---|
| Calle (< 1 km) | 0,0% |
| Ciudad (< 25 km) | 2,5% |
| Región (< 200 km) | 28,9% |
| País (< 750 km) | 64,4% |
| Continente (< 2500 km) | 85,4% |
| País correcto | 70,4% |
| Distancia mediana (km) | 431 km |
| Puntaje GeoGuessr promedio | 3.184 / 5.000 |

## Comparación de métodos de afinado (1.500 fotos)

Refinamiento de PIGEON: Haas et al., *PIGEON: Predicting Image Geolocations*, CVPR 2024, sección 3.5. Temperatura calibrada en otras 1.500 fotos de prueba.

| Métrica | Solo geoceldas | Vecinos (original) | PIGEON (clusters, T=0.02) |
|---|---|---|---|
| Calle (< 1 km) | 0,0% | 0,0% | 0,0% |
| Ciudad (< 25 km) | 2,6% | 7,9% | 10,1% |
| Región (< 200 km) | 27,6% | 30,7% | 34,3% |
| País (< 750 km) | 64,3% | 65,0% | 64,2% |
| Continente (< 2500 km) | 86,2% | 86,2% | 86,1% |
| País correcto | 70,1% | 70,1% | 70,1% |
| Distancia mediana (km) | 450 km | 419 km | 391 km |
| Puntaje GeoGuessr promedio | 3.182 / 5.000 | 3.246 / 5.000 | 3.271 / 5.000 |

## Países con mejor y peor acierto (mínimo 100 fotos de prueba)

| Mejores | Acierto | | Peores | Acierto |
|---|---|---|---|---|
| Islandia | 98% | | Laos | 16% |
| Estados Unidos | 96% | | Tanzania | 16% |
| Australia | 95% | | Madagascar | 22% |
| Japón | 95% | | Kirguistán | 23% |
| Nueva Zelanda | 94% | | Bulgaria | 27% |
| Tailandia | 90% | | Vanuatu | 28% |
| Pakistán | 90% | | Ecuador | 28% |
| Reino Unido | 87% | | Vietnam | 32% |
| Suecia | 84% | | Irak (Kurdistán) | 35% |
| Irlanda | 84% | | Perú | 36% |

> Nota: estas fotos vienen de OpenStreetView-5M (cámaras distintas a Google Street View), así que el rendimiento dentro de GeoGuessr puede variar. Las cifras no incluyen el lector de carteles (OCR) ni el razonador, que solo actúan cuando hay texto o pistas visibles.
