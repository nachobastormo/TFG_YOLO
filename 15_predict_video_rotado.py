from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo seleccionado: {dispositivo} (CUDA disponible: {torch.cuda.is_available()})")

    pesos_path = base_dir / "runs" / "pose" / "13_medium_tl_fix" / "weights" / "best.pt"
    video_path = base_dir / "dataset" / "videos" / "dos_marcas_negras_left.avi"
    salida_dir = base_dir / "runs" / "pose" / "15_predicciones_video_rotado"
    salida_dir.mkdir(parents=True, exist_ok=True)
    salida_video = salida_dir / "dos_marcas_negras_left_rotado_pred.mp4"

    if not pesos_path.exists():
        print(f"No se encontró el modelo en: {pesos_path}")
        return
    if not video_path.exists():
        print(f"No se encontró el vídeo en: {video_path}")
        return

    model = YOLO(str(pesos_path))
    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Al rotar 90 grados, el ancho y el alto se intercambian
    out_w, out_h = height, width
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(salida_video), fourcc, fps, (out_w, out_h))

    print(f"Procesando vídeo rotado 90° horario -> {salida_video}")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Gira 90 grados en sentido horario (cielo arriba, atún vertical)
        frame_rotado = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        results = model.predict(
            source=frame_rotado,
            conf=0.35,
            iou=0.45,
            imgsz=640,
            device=dispositivo,
            verbose=False,
        )

        # Dibuja cajas y keypoints sobre el fotograma rotado
        annotated_frame = results[0].plot()
        writer.write(annotated_frame)

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"Fotogramas procesados: {frame_idx}...")

    cap.release()
    writer.release()
    print(f"¡Listo! Vídeo guardado en: {salida_video} ({frame_idx} fotogramas)")


if __name__ == "__main__":
    main()