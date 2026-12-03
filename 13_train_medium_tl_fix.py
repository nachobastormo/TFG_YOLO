from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    pesos_profesor = base_dir / "20260327_yolo-pose-tuna.pt"
    if not pesos_profesor.exists():
        print(f"No se encontró {pesos_profesor}.")
        return

    model = YOLO(str(pesos_profesor))

    model.train(
        data=str(base_dir / "dataset.yaml"),
        epochs=60,
        patience=20,
        imgsz=640,
        batch=4,
        device=dispositivo,
        freeze=10,          # Congela el backbone para evitar olvido catastrófico
        lr0=0.0005,         # Learning rate más suave para fine-tuning
        fliplr=0.0,         # Evita que dorsal y ventral se promedien en el centro
        project=str(base_dir / "runs" / "pose"),
        name="13_medium_tl_fix",
        exist_ok=True,
        plots=True,
    )
    print("¡Entrenamiento 13_medium_tl_fix finalizado!")


if __name__ == "__main__":
    main()