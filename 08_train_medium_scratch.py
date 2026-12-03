from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    # Arquitectura YOLOv8 Medium desde cero (sin pesos preentrenados previos)
    model = YOLO("yolov8m-pose.yaml")

    model.train(
        data=str(base_dir / "dataset.yaml"),
        epochs=80,
        patience=20,
        imgsz=640,
        batch=4,
        device=dispositivo,
        project=str(base_dir / "runs" / "pose"),
        name="08_medium_scratch",
        exist_ok=True,
        plots=True,
    )
    print("¡Entrenamiento 08_medium_scratch finalizado!")


if __name__ == "__main__":
    main()