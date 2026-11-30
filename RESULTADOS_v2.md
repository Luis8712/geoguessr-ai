# Resultados de GeoAI

Evaluado el 30-11-2026 con **41.445 fotos de prueba** de OpenStreetView-5M que el modelo nunca vio al entrenar (entrenado con 192.327 fotos y 1928 geoceldas).

## Precisión general (centro de la geocelda)

| Métrica | Resultado |
|---|---|
| Calle (< 1 km) | 0,0% |
| Ciudad (< 25 km) | 3,9% |
| Región (< 200 km) | 32,1% |
| País (< 750 km) | 65,4% |
| Continente (< 2500 km) | 85,8% |
| País correcto | 70,0% |
| Distancia mediana (km) | 403 km |
| Puntaje GeoGuessr promedio | 3.245 / 5.000 |

## Comparación de métodos de afinado (1.500 fotos)

Refinamiento de PIGEON: Haas et al., *PIGEON: Predicting Image Geolocations*, CVPR 2024, sección 3.5. Temperatura calibrada en otras 1.500 fotos de prueba.

| Métrica | Solo geoceldas | Vecinos (original) | PIGEON (clusters, T=0.02) |
|---|---|---|---|
| Calle (< 1 km) | 0,0% | 0,0% | 0,0% |
| Ciudad (< 25 km) | 4,9% | 8,1% | 9,7% |
| Región (< 200 km) | 32,3% | 32,3% | 34,7% |
| País (< 750 km) | 65,5% | 64,7% | 65,2% |
| Continente (< 2500 km) | 85,7% | 85,9% | 85,7% |
| País correcto | 69,3% | 69,3% | 69,3% |
| Distancia mediana (km) | 405 km | 405 km | 377 km |
| Puntaje GeoGuessr promedio | 3.241 / 5.000 | 3.255 / 5.000 | 3.284 / 5.000 |

## Países con mejor y peor acierto (mínimo 100 fotos de prueba)

| Mejores | Acierto | | Peores | Acierto |
|---|---|---|---|---|
| Islandia | 97% | | Tanzania | 12% |
| Australia | 97% | | Laos | 15% |
| Estados Unidos | 96% | | Bulgaria | 16% |
| Japón | 95% | | Kirguistán | 21% |
| Nueva Zelanda | 94% | | Madagascar | 21% |
| Suecia | 92% | | Vanuatu | 24% |
| Reino Unido | 91% | | Ecuador | 31% |
| Pakistán | 89% | | Botsuana | 33% |
| Tailandia | 89% | | Irak (Kurdistán) | 36% |
| Alemania | 84% | | Vietnam | 37% |

> Nota: estas fotos vienen de OpenStreetView-5M (cámaras distintas a Google Street View), así que el rendimiento dentro de GeoGuessr puede variar. Las cifras no incluyen el lector de carteles (OCR) ni el razonador, que solo actúan cuando hay texto o pistas visibles.
