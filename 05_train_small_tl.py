from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    # Misma familia/tamaño Small que en 04 para comparar en igualdad de arquitectura
    model = YOLO("yolo26s-pose.pt")

    model.train(
        data=str(base_dir / "dataset.yaml"),
        epochs=80,
        patience=20,
        imgsz=640,
        batch=4,
        device=dispositivo,
        fliplr=0.0,  # Evita el colapso de dorsal y ventral hacia el centro
        project=str(base_dir / "runs" / "pose"),
        name="05_small_tl",
        exist_ok=True,
        plots=True,
    )
    print("¡Entrenamiento Small con Transfer Learning finalizado!")


if __name__ == "__main__":
    main()