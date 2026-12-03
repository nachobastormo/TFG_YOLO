# TFG_YOLO — Detección y Estimación de Pose en Atunes

Proyecto de Trabajo de Fin de Grado (TFG) para la **detección y estimación de pose en atunes colgados en vertical** mediante **Ultralytics YOLO**.

---

## Contexto técnico del proyecto

- **Dataset (`dataset.yaml`):** 51 imágenes etiquetadas (`41 train` / `10 val`) en vista lateral con **4 keypoints anatómicos**:
  1. `morro`
  2. `dorsal`
  3. `cola`
  4. `ventral`
- **Bloques experimentales:**
  - **Bloque Small (`yolo26s-pose`):**
    - `04_train_small_scratch.py`: entrenamiento desde cero (`yolo26s-pose.yaml`).
    - `05_train_small_tl.py`: Transfer Learning desde pesos preentrenados (`yolo26s-pose.pt`).
    - `07_predict_video.py`: inferencia sobre vídeo con el modelo Small.
  - **Bloque Medium (`yolov8m-pose`):**
    - Transfer Learning desde los pesos de referencia del tutor (`20260327_yolo-pose-tuna.pt`), transfiriendo `511/517` capas y adaptando la cabeza de `2` a `4` keypoints (`09_train_medium_tl.py`, `13_train_medium_tl_fix.py`).
    - `15_predict_video_rotado.py`: inferencia en vídeo con el mejor modelo Medium corregido.
- **Decisiones técnicas clave aplicadas:**
  - `fliplr=0.0`: desactiva el volteo horizontal para evitar que los puntos laterales (`dorsal` y `ventral`) colapsen hacia el eje central del cuerpo.
  - `freeze=10` en `13_train_medium_tl_fix.py`: congela el backbone de los pesos del tutor durante el ajuste fino (`lr0=0.0005`), evitando el olvido catastrófico. **Mejor resultado actual (`13_medium_tl_fix`):** `Box mAP50 = 0.995` y `Pose mAP50-95 = 0.927`.
  - **Corrección de orientación en vídeo (`cv2.ROTATE_90_CLOCKWISE`):** el vídeo original `dataset/videos/dos_marcas_negras_left.avi` viene girado 90° en sentido antihorario, por lo que en inferencia se rota 90° en sentido horario fotograma a fotograma antes de pasar por la red.

---

## Guía de instalación en el PC nuevo (Windows — Universidad)

### 1. Instalar herramientas base en Windows

Instalar los siguientes programas (manualmente desde sus webs oficiales o mediante `winget` en PowerShell):

1. **Git para Windows:** [git-scm.com](https://git-scm.com/download/win)
2. **Python 3.13:** [python.org](https://www.python.org/downloads/windows/)
   > **Importante:** Marcar la casilla **"Add python.exe to PATH"** en la primera pantalla del instalador.
3. **Visual Studio Code:** [code.visualstudio.com](https://code.visualstudio.com/)
4. **Docker Desktop para Windows (con WSL 2):** [docker.com/products/docker-desktop](https://www.docker.com/products/docker-desktop/)
   - Si WSL 2 no está activado aún en el equipo, abrir PowerShell como Administrador, ejecutar el siguiente comando y reiniciar Windows antes de abrir Docker Desktop:
     ```powershell
     wsl --install
     ```
   - En la instalación de Docker Desktop, dejar marcada la opción **"Use WSL 2 instead of Hyper-V"**.
5. **Drivers NVIDIA actualizados:** comprobar en terminal que `nvidia-smi` responde correctamente.

*(Opcional: instalación rápida por terminal con `winget`)*:
```powershell
winget install --id Git.Git -e --source winget
winget install --id Python.Python.3.13 -e --source winget
winget install --id Microsoft.VisualStudioCode -e --source winget
winget install --id Docker.DockerDesktop -e --source winget
```

---

### 2. Clonar el repositorio y copiar archivos pesados

```powershell
git clone https://github.com/nachobastormo/TFG_YOLO.git
cd TFG_YOLO
```

Por límites de tamaño de GitHub, los pesos (`.pt`), vídeos (`.avi`, `.mp4`), salidas (`runs/`) y la carpeta `dataset/` están ignorados en `.gitignore`. Copia manualmente (USB / Drive) en la raíz del proyecto:

1. **Pesos del tutor:**
   - `20260327_yolo-pose-tuna.pt` → en la raíz `TFG_YOLO\20260327_yolo-pose-tuna.pt`.
   - *(Opcional)* Carpeta `runs\pose\13_medium_tl_fix\weights\best.pt` si deseas ejecutar inferencia directamente sin volver a entrenar.
2. **Carpeta `dataset/`:**
   - `dataset\images\train\` y `dataset\images\val\`
   - `dataset\labels\train\` y `dataset\labels\val\`
   - `dataset\videos\dos_marcas_negras_left.avi`
   > *Nota:* Si solo necesitas regenerar `images/` y `labels/` a partir de `raw_coco/`, puedes ejecutar `python 03_convert_coco_to_yolo.py` (ten en cuenta que ese script limpia `dataset/` al regenerarlo, así que copia `dataset\videos\` **después** de ejecutarlo).
3. **Revisar `dataset.yaml`:**
   - Abre `dataset.yaml` y verifica el campo `path:`:
     ```yaml
     path: dataset # O sustitúyelo por la ruta absoluta en el PC de la universidad, ej. C:/Users/.../TFG_YOLO/dataset
     ```
   - Si Ultralytics busca el dataset en otra carpeta global por defecto, usa la ruta absoluta en `path:` o resetea el directorio raíz de Ultralytics ejecutando desde la carpeta del proyecto:
     ```powershell
     yolo settings datasets_dir="$PWD"
     ```

---

### 3. Crear entorno virtual `.venv` e instalar PyTorch (CUDA 12.4) + dependencias

Abrir una terminal **PowerShell** en la raíz del proyecto (`TFG_YOLO`) y ejecutar en orden:

```powershell
# (Solo si PowerShell bloquea la activación de scripts en el PC nuevo)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 1. Crear y activar el entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Actualizar pip
python -m pip install --upgrade pip

# 3. Instalar PyTorch con soporte GPU CUDA 12.4 ANTES de requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 4. Instalar el resto de dependencias del proyecto
pip install -r requirements.txt
```

---

### 4. Verificar GPU (CUDA) y Docker

Con el entorno `.venv` activado, comprobar que PyTorch y Ultralytics detectan la GPU NVIDIA:

```powershell
nvidia-smi
python -c "import torch, ultralytics; print('PyTorch:', torch.__version__); print('CUDA disponible:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); ultralytics.checks()"
```

Con **Docker Desktop** abierto y en ejecución, verificar Docker y el acceso a GPU desde contenedores (WSL 2):

```powershell
docker --version
docker run --rm hello-world
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

---

## Ejecución rápida de los scripts principales

```powershell
# Activar entorno si no lo está
.\.venv\Scripts\Activate.ps1

# Bloque Small (YOLO26s-pose)
python 04_train_small_scratch.py
python 05_train_small_tl.py
python 07_predict_video.py

# Bloque Medium (YOLOv8m-pose con backbone del tutor congelado)
python 13_train_medium_tl_fix.py
python 15_predict_video_rotado.py
```
