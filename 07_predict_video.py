from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    # Busca best.pt de 05_small_tl (tanto en la ruta limpia como en la duplicada anterior)
    candidatos_pesos = [
        base_dir / "runs" / "pose" / "05_small_tl" / "weights" / "best.pt",
        base_dir / "runs" / "pose" / "runs" / "pose" / "05_small_tl" / "weights" / "best.pt",
    ]
    pesos_path = next((p for p in candidatos_pesos if p.exists()), None)

    video_path = base_dir / "dataset" / "videos" / "dos_marcas_negras_left.avi"
    salida_dir = base_dir / "runs" / "pose" / "07_predicciones_video"
    salida_dir.mkdir(parents=True, exist_ok=True)
    salida_video = salida_dir / "05_small_tl_rotado.mp4"

    if pesos_path is None:
        print("No se encontró best.pt de 05_small_tl.")
        return
    if not video_path.exists():
        print(f"No se encontró el vídeo en: {video_path}")
        return

    print(f"Cargando modelo: {pesos_path}")
    print(f"Procesando vídeo rotado 90° horario: {video_path}")
    print(f"Guardando en: {salida_video}")

    model = YOLO(str(pesos_path))
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Al rotar 90 grados, ancho y alto se intercambian
    out_w, out_h = height, width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(salida_video), fourcc, fps, (out_w, out_h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rotado = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        results = model.predict(
            source=frame_rotado,
            conf=0.35,
            iou=0.45,
            imgsz=640,
            device=dispositivo,
            verbose=False,
        )

        writer.write(results[0].plot())
        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"Fotogramas procesados: {frame_idx}...")

    cap.release()
    writer.release()
    print(f"¡Predicción de vídeo finalizada! Guardado en: {salida_video} ({frame_idx} fotogramas)")


if __name__ == "__main__":
    main()