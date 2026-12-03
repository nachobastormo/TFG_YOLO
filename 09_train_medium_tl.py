from pathlib import Path
import torch
from ultralytics import YOLO


def main():
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    pesos_profesor = base_dir / "20260327_yolo-pose-tuna.pt"
    if not pesos_profesor.exists():
        print(f"No se encontró {pesos_profesor}. Comprueba que esté en la carpeta del proyecto.")
        return

    # Transfer Learning desde los pesos YOLOv8 Medium entrenados por tu profesor
    model = YOLO(str(pesos_profesor))

    model.train(
        data=str(base_dir / "dataset.yaml"),
        epochs=80,
        patience=20,
        imgsz=640,
        batch=4,
        device=dispositivo,
        project=str(base_dir / "runs" / "pose"),
        name="09_medium_tl",
        exist_ok=True,
        plots=True,
    )
    print("¡Entrenamiento 09_medium_tl finalizado!")


if __name__ == "__main__":
    main()