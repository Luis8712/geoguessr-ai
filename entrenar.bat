@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal

rem ==== Ajustes ====
rem Mas shards = mas fotos = mas preciso (cada shard son ~50 mil fotos).
set SHARDS=4
set EPOCAS=15
rem ==================

echo.
echo ============================================================
echo  Entrenamiento GeoAI  (shards: %SHARDS%, epocas: %EPOCAS%)
echo  Puedes cerrar esta ventana y volver a abrirla: los pasos
echo  ya hechos se saltan automaticamente.
echo ============================================================

if exist "data\osv5m\.descarga_ok_%SHARDS%" (
  echo [1/5] Datos ya descargados, se salta.
) else (
  echo [1/5] Descargando fotos de OpenStreetView-5M... ^(lo mas lento^)
  python scripts\download_osv5m.py --shards %SHARDS% --out data\osv5m || goto :error
  type nul > "data\osv5m\.descarga_ok_%SHARDS%"
)

if exist "artifacts\emb_train.npy" (
  echo [2/5] Embeddings de entrenamiento ya calculados, se salta.
) else (
  echo [2/5] Calculando embeddings de entrenamiento con la GPU...
  python scripts\embed_dataset.py --data data\osv5m --split train --batch 32 || goto :error
)

if exist "artifacts\emb_test.npy" (
  echo [3/5] Embeddings de prueba ya calculados, se salta.
) else (
  echo [3/5] Calculando embeddings de prueba...
  python scripts\embed_dataset.py --data data\osv5m --split test --batch 32 || goto :error
)

echo [4/5] Construyendo geoceldas...
python scripts\build_geocells.py --min-size 50 --max-size 1500 || goto :error

echo [5/5] Entrenando (vas a ver la precision subir en cada epoca)...
python scripts\train_head.py --epochs %EPOCAS% --refine-eval || goto :error

echo.
echo ============================================================
echo  LISTO. Reinicia el servidor (python server.py) y va a usar
echo  el modelo entrenado automaticamente.
echo ============================================================
pause
exit /b 0

:error
echo.
echo *** Hubo un error. Copia lo que aparece arriba y pegaselo a Claude. ***
pause
exit /b 1
