# CONTEXTO_TFG — Resumen del Proyecto

## 1. Objetivo del proyecto y estado actual general

- **Objetivo:** Desarrollar un sistema de visión por computador basado en **Ultralytics YOLO Pose** para la **detección y estimación de pose anatómica en atunes colgados en vertical** (vista lateral), prediciendo la caja delimitadora (`0: pez`) y **4 keypoints anatómicos**: `morro`, `dorsal`, `cola` y `ventral`.
- **Dataset actual:** 51 imágenes etiquetadas (`41 train` / `10 val`) convertidas desde formato COCO (`raw_coco/annotations.json`), definidas en `dataset.yaml` con `kpt_shape: [4, 3]` y `flip_idx: [0, 1, 2, 3]`.
- **Estado actual general:**
  - Se han completado y comparado dos bloques experimentales principales: **Small (`yolo26s-pose`)** y **Medium (`yolov8m-pose`)**, evaluando entrenamiento desde cero frente a Transfer Learning.
  - Se diagnosticaron y resolvieron los tres problemas críticos detectados durante las pruebas (emparejamiento de cajas manuales en COCO, colapso de puntos laterales por volteo horizontal y olvido catastrófico + orientación girada en vídeo).
  - El **mejor modelo actual** es **`13_medium_tl_fix`** (`yolov8m-pose` mediante Transfer Learning desde los pesos del tutor `20260327_yolo-pose-tuna.pt`), alcanzando **`Box mAP50 = 0.995`** y **`Pose mAP50-95 = 0.927–0.944`** en validación y una inferencia estable sobre vídeo real (`dataset/videos/dos_marcas_negras_left.avi`) una vez corregida su orientación.

---

## 2. Arquitectura y estructura de archivos relevantes que hemos creado o modificado

```text
TFG_YOLO/
├── dataset.yaml                  # Definición del dataset YOLO Pose (1 clase: pez, kpt_shape [4, 3], flip_idx [0, 1, 2, 3])
├── raw_coco/annotations.json     # Anotaciones originales en formato COCO (cajas manuales y 4 keypoints)
├── 03_convert_coco_to_yolo.py    # Conversión COCO -> YOLO Pose con split determinista 80/20 (SEED=42)
│
├── # --- Bloque Small (YOLO26s-pose) ---
├── 04_train_small_scratch.py     # Entrenamiento YOLO26s-pose desde cero (yolo26s-pose.yaml, fliplr=0.0)
├── 05_train_small_tl.py          # Transfer Learning con yolo26s-pose.pt (fliplr=0.0)
├── 07_predict_video.py           # Inferencia en vídeo de 05_small_tl con rotación 90° horario
│
├── # --- Bloque Medium (YOLOv8m-pose) y diagnóstico ---
├── 08_train_medium_scratch.py    # Entrenamiento YOLOv8m-pose desde cero (yolov8m-pose.yaml)
├── 09_train_medium_tl.py         # Primer Transfer Learning desde 20260327_yolo-pose-tuna.pt (sin congelar backbone)
├── 10_predict_video_medium.py    # Inferencia en vídeo inicial del bloque Medium (09_medium_tl, conf=0.6)
├── 11_check_labels_vs_pred.py    # Recopilación de val_batch labels vs. pred para auditoría visual
├── 12_test_profesor_video.py     # Prueba directa del modelo original del tutor sobre el vídeo bruto
├── 13_train_medium_tl_fix.py     # Mejor entrenamiento: TL del tutor con freeze=10, lr0=0.0005 y fliplr=0.0
├── 14_predict_video_fix.py       # Inferencia diagnóstica de 13_medium_tl_fix sobre vídeo sin rotar
├── 15_predict_video_rotado.py    # Inferencia final de 13_medium_tl_fix rotando 90° horario -> salida .mp4
│
├── # --- Análisis y referencia ---
├── 06_plot_loss.py               # Gráficas suavizadas de Box Loss y Pose Loss (Train vs. Val)
└── yolo26pose_tune.py            # Script de referencia del tutor para búsqueda de hiperparámetros (Ray Tune + W&B)
```

*Recursos locales clave utilizados por los scripts:*
- `20260327_yolo-pose-tuna.pt`: pesos base del tutor (`yolov8m-pose` entrenado originalmente con 2 keypoints).
- `dataset/`: imágenes y etiquetas YOLO (`images/`, `labels/`) y vídeo de evaluación (`dataset/videos/dos_marcas_negras_left.avi`).
- `runs/pose/`: pesos entrenados (destacando `runs/pose/13_medium_tl_fix/weights/best.pt`), métricas (`results.csv`), gráficas y vídeos resultantes.

---

## 3. Decisiones técnicas importantes que hemos tomado (y el porqué)

1. **Emparejamiento de `bbox` manual y keypoints en `03_convert_coco_to_yolo.py`:**
   - *Por qué:* En el JSON de COCO, las cajas delimitadoras manuales y los keypoints podían venir en anotaciones separadas dentro de la misma imagen. Se implementó un emparejamiento automático (con cálculo de caja de respaldo con margen `10%` en X y `15%` en Y solo si faltase caja manual) para preservar anotaciones limpias sin recortar aletas ni cola.
2. **Desactivación del volteo horizontal (`fliplr=0.0`) y `flip_idx: [0, 1, 2, 3]`:**
   - *Por qué:* En una vista lateral de atún, `dorsal` y `ventral` no son puntos simétricos intercambiables como izquierda/derecha en humanos. Con el aumento por defecto (`fliplr=0.5`), los keypoints laterales colapsaban hacia el centro del cuerpo al promediarse ambas orientaciones; fijar `fliplr=0.0` eliminó el problema.
3. **Transfer Learning adaptando la cabeza de 2 a 4 keypoints con `freeze=10` y `lr0=0.0005` (`13_train_medium_tl_fix.py`):**
   - *Por qué:* Al cargar `20260327_yolo-pose-tuna.pt`, Ultralytics transfiere `511/517` capas y reinicializa únicamente la cabeza de salida para los 4 keypoints. Al entrenar toda la red sin congelar con solo 41 imágenes (`09_medium_tl`), se producía olvido catastrófico y caía la generalización en vídeo. Congelar el backbone (`freeze=10`) y usar un learning rate conservador (`lr0=0.0005`) preservó las representaciones visuales del tutor y elevó notablemente el rendimiento en pose.
4. **Rotación de 90° en sentido horario (`cv2.ROTATE_90_CLOCKWISE`) en inferencia de vídeo:**
   - *Por qué:* Las pruebas de control (`12_test_profesor_video.py` y `14_predict_video_fix.py`) confirmaron que `dos_marcas_negras_left.avi` viene grabado girado 90° en sentido antihorario (atún horizontal), mientras que los modelos se entrenaron con ejemplares verticales. Rotar cada fotograma con OpenCV antes de predecir (`07_predict_video.py` y `15_predict_video_rotado.py`) alineó el vídeo con el dominio de entrenamiento.

---

## 4. Funcionalidades completadas hasta el momento

- Conversión reproducible de anotaciones COCO a formato YOLO Pose (`41 train` / `10 val`).
- Batería completa de entrenamientos comparativos:
  - `04_small_scratch` (`yolo26s-pose` desde cero, `fliplr=0.0`).
  - `05_small_tl` (`yolo26s-pose` con Transfer Learning, `fliplr=0.0`).
  - `08_medium_scratch` (`yolov8m-pose` desde cero).
  - `09_medium_tl` (`yolov8m-pose` desde pesos del tutor sin congelar).
  - `13_medium_tl_fix` (`yolov8m-pose` desde pesos del tutor con `freeze=10`, `lr0=0.0005` y `fliplr=0.0` — **mejor modelo actual**).
- Herramientas de inspección y análisis: curvas suavizadas de pérdida (`06_plot_loss.py`) y agrupación de imágenes de validación etiquetas vs. predicciones (`11_check_labels_vs_pred.py`).
- Pipeline de inferencia sobre vídeo real con corrección de orientación y exportación a `.mp4`, operativo tanto para el bloque Small (`07_predict_video.py`) como para el bloque Medium (`15_predict_video_rotado.py`).

---

## 5. Problemas conocidos o pendientes y el punto exacto en el que nos hemos quedado (próximos pasos inmediatos)

### Problemas conocidos o pendientes
- **Tamaño reducido del dataset (`51` imágenes, `10` en validación):** Aunque `freeze=10` controla el sobreajuste del backbone, conviene validar sobre más ejemplares, iluminaciones y vídeos distintos para medir la generalización real.
- **Rotación fija en scripts de inferencia:** `07_predict_video.py` y `15_predict_video_rotado.py` aplican siempre `cv2.ROTATE_90_CLOCKWISE`; si se incorporan vídeos grabados ya en vertical o con otra orientación, habrá que hacer configurable la rotación.
- **Pequeños desajustes en scripts de comparativa:**
  - `06_plot_loss.py` aún no incluye `13_medium_tl_fix` en su lista `experimentos` para generar la gráfica de pérdida con el mismo formato que `04`, `05`, `08` y `09`.
  - `08_train_medium_scratch.py` y `09_train_medium_tl.py` no llevan fijado `fliplr=0.0` (se incorporó posteriormente tras el diagnóstico); tenerlo en cuenta si se reejecuta una comparativa homogénea para la memoria del TFG.

### Punto exacto actual y próximos pasos inmediatos
El proyecto está en el punto de **transición al PC nuevo de la universidad** con el modelo `13_medium_tl_fix` y la inferencia sobre vídeo rotado (`15_predict_video_rotado.py`) validados.

**Próximos pasos inmediatos:**
1. Verificar la ejecución de `13_train_medium_tl_fix.py` y `15_predict_video_rotado.py` en el nuevo equipo y validar la ruta `path:` de `dataset.yaml` con los datos locales.
2. Añadir `13_medium_tl_fix` a `06_plot_loss.py` y consolidar la tabla/gráficas comparativas finales (Small vs. Medium, Scratch vs. Transfer Learning) para la memoria del TFG.
3. Probar el modelo con nuevos vídeos/capturas, valorar la ampliación del dataset o ajuste fino de hiperparámetros, y avanzar hacia la explotación de los 4 keypoints predichos (`morro`, `dorsal`, `cola`, `ventral`) para el cálculo biométrico/geométrico y el posible despliegue en Docker.
