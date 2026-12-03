# CONTEXTO_TFG — Resumen de Estado y Continuidad del Proyecto

## 1. Objetivo del proyecto y estado actual general

- **Objetivo:** Desarrollar un sistema de visión por computador basado en **Ultralytics YOLO Pose** para la **detección automática y estimación de pose anatómica en atunes colgados en vertical** (vista lateral), identificando la caja delimitadora del ejemplar (`0: pez`) y **4 puntos clave (keypoints)**: `morro`, `dorsal`, `cola` y `ventral`.
- **Estado actual general:**
  - El pipeline completo de datos, entrenamiento comparativo (arquitecturas Small y Medium, desde cero vs. Transfer Learning), diagnóstico de errores geométricos e inferencia sobre vídeo real está operativo y validado.
  - Con el dataset actual de **51 imágenes etiquetadas (`41 train` / `10 val`)**, el mejor modelo obtenido es **`13_medium_tl_fix`** (`yolov8m-pose` ajustado desde los pesos previos del tutor), alcanzando **`Box mAP50 = 0.995`** y **`Pose mAP50-95 ≈ 0.927–0.944`** en validación y detectando de forma estable en vídeo real tras corregir la orientación de captura.
  - El repositorio de GitHub (`main`) ya está limpio, documentado y listo para trasladar el desarrollo al nuevo PC Windows de la universidad (donde se incorporará también **Docker Desktop** con GPU).

---

## 2. Arquitectura y estructura de archivos relevantes que hemos creado o modificado

```text
TFG_YOLO/
├── dataset.yaml                  # Configuración YOLO Pose: ruta dataset, 1 clase (pez), kpt_shape [4, 3], flip_idx
├── 03_convert_coco_to_yolo.py    # Conversión COCO (raw_coco/annotations.json) -> formato YOLO Pose (train/val 80/20)
│
├── # --- Bloque Small (YOLO26s-pose) ---
├── 04_train_small_scratch.py     # Entrenamiento YOLO26s-pose desde cero (yolo26s-pose.yaml, fliplr=0.0)
├── 05_train_small_tl.py          # Transfer Learning con pesos oficiales yolo26s-pose.pt (fliplr=0.0)
├── 07_predict_video.py           # Inferencia en vídeo con 05_small_tl rotando fotogramas 90° horario
│
├── # --- Bloque Medium (YOLOv8m-pose) y diagnóstico ---
├── 08_train_medium_scratch.py    # Entrenamiento YOLOv8m-pose desde cero (yolov8m-pose.yaml)
├── 09_train_medium_tl.py         # Primer Transfer Learning desde pesos del tutor (sin freeze ni fliplr=0.0)
├── 10_predict_video_medium.py    # Inferencia inicial en vídeo con el modelo Medium (09_medium_tl)
├── 11_check_labels_vs_pred.py    # Recopilación de imágenes val_batch labels vs. pred para inspección visual
├── 12_test_profesor_video.py     # Prueba directa de 20260327_yolo-pose-tuna.pt sobre el vídeo bruto
├── 13_train_medium_tl_fix.py     # Entrenamiento definitivo corregido (freeze=10, lr0=0.0005, fliplr=0.0)
├── 14_predict_video_fix.py       # Inferencia de 13_medium_tl_fix sobre vídeo sin rotar (control diagnóstico)
├── 15_predict_video_rotado.py    # Inferencia final de 13_medium_tl_fix rotando 90° horario -> salida .mp4
│
├── # --- Utilidades, referencia y entorno ---
├── 06_plot_loss.py               # Generación de gráficas comparativas suavizadas de Box Loss y Pose Loss
├── yolo26pose_tune.py            # Script de referencia del tutor para búsqueda de hiperparámetros (Ray Tune + W&B)
├── raw_coco/annotations.json     # Anotaciones originales en formato COCO (cajas y keypoints)
├── requirements.txt              # Dependencias de Python exportadas desde .venv (sin paquetes +cu124)
├── .gitignore                    # Exclusión de .venv/, runs/, dataset/, weights/, *.pt, *.avi, *.mp4
└── README.md                     # Guía paso a paso de puesta en marcha en el PC Windows de la universidad
```

*Archivos locales necesarios pero excluidos de Git por tamaño (copia manual):*
- `20260327_yolo-pose-tuna.pt`: pesos de referencia del tutor (`yolov8m-pose` entrenado originalmente con 2 keypoints).
- `dataset/`: imágenes/etiquetas convertidas (`images/`, `labels/`) y vídeo de prueba (`dataset/videos/dos_marcas_negras_left.avi`).
- `runs/`: pesos resultantes de los experimentos (destacando `runs/pose/13_medium_tl_fix/weights/best.pt`), métricas (`results.csv`), gráficas y vídeos predichos.

---

## 3. Decisiones técnicas importantes que hemos tomado (y el porqué)

1. **Emparejamiento de anotaciones separadas en `03_convert_coco_to_yolo.py`:**
   - *Por qué:* En el archivo exportado en formato COCO (`raw_coco/annotations.json`), las cajas manuales (`bbox`) y los `keypoints` podían aparecer como anotaciones independientes sobre la misma imagen. El script empareja ambas automáticamente y aplica un cálculo de caja de respaldo con margen (`10%` horizontal, `15%` vertical) solo si faltase caja manual, evitando perder ejemplares o recortar extremos anatómicos.
2. **Desactivación del volteo horizontal (`fliplr=0.0`) y `flip_idx: [0, 1, 2, 3]`:**
   - *Por qué:* A diferencia de una pose humana frontal (hombro izquierdo/derecho), en vista lateral de un pez los puntos `dorsal` y `ventral` corresponden a rasgos morfológicos distintos (lomo frente a vientre). Con el aumento por defecto (`fliplr=0.5`), al voltear la imagen sin simetría real la red acababa colapsando ambos puntos hacia la espina central para minimizar el error medio. Fijar `fliplr=0.0` resolvió la localización lateral.
3. **Transfer Learning adaptando cabeza (`2 → 4` keypoints) con `freeze=10` y `lr0=0.0005` (`13_train_medium_tl_fix.py`):**
   - *Por qué:* Los pesos del tutor (`20260327_yolo-pose-tuna.pt`) son un `yolov8m-pose` ya especializado visualmente en atunes (se transfieren `511/517` capas y solo se reinicializa la cabeza final para pasar de 2 a 4 keypoints). Al entrenar toda la red sin restricciones sobre solo 41 imágenes (`09_medium_tl`), se producía **olvido catastrófico** del backbone y caía la capacidad de detección en vídeo nuevo. Congelar las 10 primeras capas (`freeze=10`) y bajar el learning rate inicial (`lr0=0.0005`) conservó las características visuales del tutor mientras aprendía con precisión los 4 keypoints nuevos.
4. **Rotación de 90° en sentido horario (`cv2.ROTATE_90_CLOCKWISE`) durante la inferencia en vídeo:**
   - *Por qué:* Las pruebas diagnósticas (`12_test_profesor_video.py` y `14_predict_video_fix.py`) revelaron que `dos_marcas_negras_left.avi` venía grabado girado 90° en sentido antihorario (atunes horizontales), rompiendo la invarianza espacial respecto a las imágenes verticales de entrenamiento. Rotar fotograma a fotograma con OpenCV antes de `model.predict()` (`07_predict_video.py` y `15_predict_video_rotado.py`) restableció la detección y la pose en vídeo.
5. **Exclusión de `torch`/`torchvision`/`torchaudio` de `requirements.txt` y bloqueo de binarios en `.gitignore`:**
   - *Por qué:* Los paquetes con compilación local `+cu124` fallan si `pip` intenta resolverlos desde el índice estándar de PyPI; instalarlos explícitamente con `--index-url https://download.pytorch.org/whl/cu124` antes de `requirements.txt` garantiza portabilidad limpia en el nuevo equipo Windows.

---

## 4. Funcionalidades completadas hasta el momento

- Conversión íntegra y determinista (`SEED=42`) del dataset etiquetado de COCO a YOLO Pose (`41 train` / `10 val`).
- Entrenamiento y evaluación de los **5 experimentos principales**:
  - `04_small_scratch`: `yolo26s-pose` entrenado desde cero.
  - `05_small_tl`: `yolo26s-pose` con Transfer Learning generalista y `fliplr=0.0`.
  - `08_medium_scratch`: `yolov8m-pose` entrenado desde cero.
  - `09_medium_tl`: `yolov8m-pose` desde pesos del tutor sin congelado.
  - `13_medium_tl_fix`: `yolov8m-pose` desde pesos del tutor con `freeze=10`, `lr0=0.0005` y `fliplr=0.0` (**mejor modelo actual**).
- Scripts de auditoría visual y métricas: exportación de curvas suavizadas Train vs. Val (`06_plot_loss.py`) y comparativa directa de batches de validación (`11_check_labels_vs_pred.py`).
- Pipeline de inferencia sobre vídeo AVI con rotación geométrica y renderizado en MP4 (`07_predict_video.py` para Small y `15_predict_video_rotado.py` para Medium).
- Preparación y subida del repositorio a GitHub con documentación de despliegue (`README.md`), dependencias limpias (`requirements.txt`) y control de archivos pesados (`.gitignore`).

---

## 5. Problemas conocidos o pendientes y el punto exacto en el que nos hemos quedado (próximos pasos inmediatos)

### Problemas conocidos / aspectos pendientes
- **Tamaño reducido del dataset propio (`51` imágenes):** `freeze=10` evita el sobreajuste del backbone, pero contar con solo 10 imágenes de validación limita la diversidad estadística (iluminación, distancia, oclusiones). Conviene ampliar el dataset o combinarlo con más capturas reales/sintéticas en la siguiente fase.
- **Rotación fija en scripts de vídeo:** `07_predict_video.py` y `15_predict_video_rotado.py` aplican siempre `cv2.ROTATE_90_CLOCKWISE` pensado para cámaras montadas como en `dos_marcas_negras_left.avi`; si se procesan vídeos ya verticales u orientados al lado opuesto, habrá que parametrizar el ángulo de rotación.
- **Actualización menor en scripts comparativos:**
  - `06_plot_loss.py` genera gráficas para `04`, `05`, `08` y `09`, pero aún no incluye `13_medium_tl_fix` en su lista `experimentos`.
  - `08_train_medium_scratch.py` y `09_train_medium_tl.py` se ejecutaron antes de fijar `fliplr=0.0` (que sí está aplicado en `04`, `05` y `13`), algo a tener presente al redactar la comparativa experimental de la memoria.
- **Dependencia de copia manual de archivos pesados:** Al clonar el repositorio en otro PC, los scripts de entrenamiento e inferencia no funcionarán hasta copiar manualmente `dataset/` y `20260327_yolo-pose-tuna.pt` (y verificar `path:` en `dataset.yaml`).

### Punto exacto actual y próximos pasos inmediatos
Nos encontramos justo en la **transición del proyecto desde el PC personal al nuevo PC Windows de la universidad** (con el código ya subido en `origin/main`, salvo este propio documento si aún no se ha hecho commit).

**Próximos pasos inmediatos al abrir el proyecto en el PC de la universidad:**
1. **Replicar el entorno base:** Seguir `README.md` para clonar el repositorio, copiar por USB/Drive `dataset/` y `20260327_yolo-pose-tuna.pt` (y opcionalmente `runs/`), crear `.venv` con PyTorch `cu124` + `requirements.txt` y validar acceso a la GPU NVIDIA tanto en Python como en **Docker Desktop (WSL 2)**.
2. **Contenerización con Docker:** Crear el `Dockerfile` / `docker-compose.yml` del proyecto aprovechando Docker Desktop con soporte `--gpus all` en el equipo de la universidad para garantizar reproducibilidad total del despliegue.
3. **Consolidación experimental y memoria del TFG:** Incluir `13_medium_tl_fix` en `06_plot_loss.py`, validar el modelo sobre nuevos vídeos/imágenes de planta o laboratorio, evaluar si procede ampliar datos o ajustar hiperparámetros, y explotar las coordenadas de los 4 keypoints predichos (`morro`, `dorsal`, `cola`, `ventral`) para las mediciones biométricas/análisis final del TFG.
