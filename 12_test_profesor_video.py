from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    pesos_profesor = base_dir / "20260327_yolo-pose-tuna.pt"
    video_path = base_dir / "dataset" / "videos" / "dos_marcas_negras_left.avi"
    salida_dir = base_dir / "runs" / "pose" / "12_test_profesor_video" / "original_conf025"

    if not pesos_profesor.exists():
        print(f"No se encontró el modelo del profesor en: {pesos_profesor}")
        return

    if not video_path.exists():
        print(f"No se encontró el vídeo en: {video_path}")
        return

    print(f"Probando modelo original: {pesos_profesor}")
    print(f"Vídeo: {video_path}")
    print(f"Guardando resultado en: {salida_dir}")

    model = YOLO(str(pesos_profesor))

    model.predict(
        source=str(video_path),
        conf=0.25,      # Umbral bajo para ver si detecta algo aunque sea con poca confianza
        iou=0.45,
        imgsz=640,
        device=dispositivo,
        save=True,
        project=str(salida_dir.parent),
        name=salida_dir.name,
        exist_ok=True,
    )

    print("¡Prueba finalizada!")


if __name__ == "__main__":
    main()