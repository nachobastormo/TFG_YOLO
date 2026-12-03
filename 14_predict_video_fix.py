from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    pesos_path = base_dir / "runs" / "pose" / "13_medium_tl_fix" / "weights" / "best.pt"
    video_path = base_dir / "dataset" / "videos" / "dos_marcas_negras_left.avi"
    salida_dir = base_dir / "runs" / "pose" / "14_predicciones_video_fix" / "13_medium_tl_fix_conf025"

    if not pesos_path.exists():
        print(f"No se encontró el modelo en: {pesos_path}")
        return

    if not video_path.exists():
        print(f"No se encontró el vídeo en: {video_path}")
        return

    print(f"Cargando modelo: {pesos_path}")
    print(f"Procesando vídeo: {video_path}")
    print(f"Guardando resultado en: {salida_dir}")

    model = YOLO(str(pesos_path))

    model.predict(
        source=str(video_path),
        conf=0.25,
        iou=0.45,
        imgsz=640,
        device=dispositivo,
        save=True,
        project=str(salida_dir.parent),
        name=salida_dir.name,
        exist_ok=True,
    )

    print("¡Predicción finalizada!")


if __name__ == "__main__":
    main()