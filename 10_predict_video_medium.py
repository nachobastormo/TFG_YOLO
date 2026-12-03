from pathlib import Path
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    # Prioriza el modelo Medium con Transfer Learning (09), y si no, el Medium desde cero (08)
    candidatos_pesos = [
        base_dir / "runs" / "pose" / "09_medium_tl" / "weights" / "best.pt",
        base_dir / "runs" / "pose" / "runs" / "pose" / "09_medium_tl" / "weights" / "best.pt",
        base_dir / "runs" / "pose" / "08_medium_scratch" / "weights" / "best.pt",
        base_dir / "runs" / "pose" / "runs" / "pose" / "08_medium_scratch" / "weights" / "best.pt",
    ]
    pesos_path = next((p for p in candidatos_pesos if p.exists()), None)

    video_path = base_dir / "dataset" / "videos" / "dos_marcas_negras_left.avi"
    salida_dir = base_dir / "runs" / "pose" / "10_predicciones_video_medium" / "09_medium_tl"

    if pesos_path is None:
        print("No se encontró best.pt de 09_medium_tl ni de 08_medium_scratch.")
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
        conf=0.6,       # Limpia cajas fantasma de baja confianza (0.3-0.5) vistas en validación
        iou=0.45,
        imgsz=640,
        device=dispositivo,
        save=True,
        project=str(salida_dir.parent),
        name=salida_dir.name,
        exist_ok=True,
    )

    print("¡Predicción en vídeo con modelo Medium finalizada!")


if __name__ == "__main__":
    main()