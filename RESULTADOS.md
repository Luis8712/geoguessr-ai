# Resultados de GeoAI

Evaluado el 29-11-2026 con **41.445 fotos de prueba** de OpenStreetView-5M que el modelo nunca vio al entrenar (entrenado con 192.327 fotos y 776 geoceldas).

## Precisión general (geoceldas)

| Métrica | Resultado |
|---|---|
| Calle (< 1 km) | 0,0% |
| Ciudad (< 25 km) | 2,6% |
| Región (< 200 km) | 29,4% |
| País (< 750 km) | 65,0% |
| Continente (< 2500 km) | 85,6% |
| País correcto | 70,3% |
| Distancia mediana (km) | 422 km |
| Puntaje GeoGuessr promedio | 3.203 / 5.000 |

## Efecto del afinado por vecinos (3.000 fotos)

| Métrica | Solo geoceldas | Con afinado |
|---|---|---|
| Calle (< 1 km) | 0,0% | 0,0% |
| Ciudad (< 25 km) | 2,4% | 8,2% |
| Región (< 200 km) | 28,2% | 32,2% |
| País (< 750 km) | 63,8% | 65,3% |
| Continente (< 2500 km) | 85,5% | 86,5% |
| País correcto | 69,7% | 69,7% |
| Distancia mediana (km) | 446 km | 405 km |
| Puntaje GeoGuessr promedio | 3.174 / 5.000 | 3.269 / 5.000 |

## Países con mejor y peor acierto (mínimo 100 fotos de prueba)

| Mejores | Acierto | | Peores | Acierto |
|---|---|---|---|---|
| Islandia | 97% | | Tanzania | 18% |
| Australia | 95% | | Madagascar | 26% |
| Estados Unidos | 94% | | Ecuador | 30% |
| Japón | 94% | | Vanuatu | 30% |
| Nueva Zelanda | 92% | | Kirguistán | 35% |
| Pakistán | 91% | | Perú | 40% |
| Reino Unido | 88% | | Colombia | 41% |
| Tailandia | 84% | | Vietnam | 42% |
| Irlanda | 83% | | Egipto | 43% |
| Suecia | 81% | | Irak (Kurdistán) | 45% |

> Nota: estas fotos vienen de OpenStreetView-5M (cámaras distintas a Google Street View), así que el rendimiento dentro de GeoGuessr puede variar. Las cifras no incluyen el lector de carteles (OCR) ni el razonador, que solo actúan cuando hay texto o pistas visibles.
