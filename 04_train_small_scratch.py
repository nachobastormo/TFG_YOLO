from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    # Arquitectura YOLO26 Small sin pesos preentrenados (desde cero)
    model = YOLO("yolo26s-pose.yaml")

    model.train(
        data=str(base_dir / "dataset.yaml"),
        epochs=80,
        patience=20,
        imgsz=640,
        batch=4,
        device=dispositivo,
        fliplr=0.0,  # Evita el colapso de dorsal y ventral hacia el centro
        project=str(base_dir / "runs" / "pose"),
        name="04_small_scratch",
        exist_ok=True,
        plots=True,
    )
    print("¡Entrenamiento Small desde cero finalizado!")


if __name__ == "__main__":
    main()