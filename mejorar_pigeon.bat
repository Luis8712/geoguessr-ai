@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal

echo.
echo ============================================================
echo  Mejoras del paper de PIGEON (Haas et al., CVPR 2024)
echo  1) Refinamiento jerarquico por clusters (seccion 3.5)
echo  2) Geoceldas semanticas v2: admin 2 + OPTICS/Voronoi (3.1)
echo  Tu modelo actual NO se borra: lo nuevo va a artifacts_v2.
echo ============================================================

echo.
echo [1/7] Clusters de ubicacion para tu modelo actual...
python scripts\build_clusters.py --art artifacts || goto :error

echo.
echo [2/7] Evaluando tu modelo actual (calibra la temperatura)...
python scripts\evaluar.py --art artifacts --refinar 3000 --calibrar --out RESULTADOS.md || goto :error

echo.
echo [3/7] Agregando comunas/condados (admin 2) a los datos...
python scripts\add_subregions.py --data data\osv5m --art artifacts --out artifacts_v2 || goto :error

echo.
echo [4/7] Construyendo geoceldas semanticas v2...
python scripts\build_geocells.py --art artifacts_v2 --v2 --min-size 50 --max-size 1500 || goto :error

echo.
echo [5/7] Entrenando el modelo v2 (usa los embeddings que ya tienes)...
python scripts\train_head.py --art artifacts_v2 --emb-dir artifacts --epochs 15 || goto :error

echo.
echo [6/7] Clusters de ubicacion para el modelo v2...
python scripts\build_clusters.py --art artifacts_v2 || goto :error

echo.
echo [7/7] Evaluando el modelo v2...
python scripts\evaluar.py --art artifacts_v2 --emb-dir artifacts --refinar 3000 --calibrar --out RESULTADOS_v2.md || goto :error

echo.
echo ============================================================
echo  LISTO. Compara RESULTADOS.md (actual) con RESULTADOS_v2.md.
echo  - El servidor ya usa el refinamiento de PIGEON con el modelo actual.
echo  - Si v2 es mejor, inicia el servidor asi:
echo      python server.py --llm ollama --artifacts artifacts_v2
echo ============================================================
pause
exit /b 0

:error
echo.
echo *** Hubo un error. Copia lo que aparece arriba y pegaselo a Claude. ***
pause
exit /b 1
