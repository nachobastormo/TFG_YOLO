import json
import random
import shutil
from pathlib import Path

# Configuración de rutas
JSON_PATH = Path("raw_coco/annotations.json")
if not JSON_PATH.exists() and Path("raw_coco/Tuna_Scanner.json").exists():
    JSON_PATH = Path("raw_coco/Tuna_Scanner.json")

SRC_IMAGES_DIR = Path("raw_coco/images")
OUTPUT_DIR = Path("dataset")

VAL_RATIO = 0.2
SEED = 42


def create_dirs():
    # Limpiar y recrear carpetas para no mezclar etiquetas antiguas
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    for split in ["train", "val"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def has_valid_bbox(ann):
    bbox = ann.get("bbox", [])
    return bool(bbox and len(bbox) >= 4 and bbox[2] > 0 and bbox[3] > 0)


def pair_annotations_for_image(anns):
    """Empareja anotaciones con keypoints y anotaciones bbox manuales dentro de una imagen."""
    kpt_anns = []
    bbox_only_anns = []

    for ann in anns:
        kpts = ann.get("keypoints", [])
        has_kpts = bool(kpts) and any(kpts[i + 2] > 0 for i in range(0, len(kpts), 3))

        if has_kpts:
            kpt_anns.append(ann)
        elif has_valid_bbox(ann):
            bbox_only_anns.append(ann)

    paired = []
    used_bbox_indices = set()

    for k_ann in kpt_anns:
        chosen_bbox = None

        # 1. Si esta misma anotación ya trae bbox válida, la usamos
        if has_valid_bbox(k_ann):
            chosen_bbox = k_ann["bbox"]
        else:
            # 2. Si hay una bbox suelta sin emparejar, elegimos la primera disponible
            for idx, b_ann in enumerate(bbox_only_anns):
                if idx not in used_bbox_indices:
                    chosen_bbox = b_ann["bbox"]
                    used_bbox_indices.add(idx)
                    break

        paired.append((k_ann["keypoints"], chosen_bbox))

    return paired


def main():
    if not JSON_PATH.exists():
        print(f"Error: No se encuentra el archivo {JSON_PATH}")
        return

    create_dirs()

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    images_info = {img["id"]: img for img in data.get("images", [])}

    img_to_anns = {}
    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        img_to_anns.setdefault(img_id, []).append(ann)

    # Considerar válidas solo imágenes que tengan al menos un par con keypoints
    valid_img_ids = []
    for img_id in images_info.keys():
        if img_id in img_to_anns and pair_annotations_for_image(img_to_anns[img_id]):
            valid_img_ids.append(img_id)

    random.seed(SEED)
    random.shuffle(valid_img_ids)

    n_val = int(len(valid_img_ids) * VAL_RATIO)
    val_ids = set(valid_img_ids[:n_val])

    processed_count = 0
    manual_bbox_count = 0
    auto_bbox_count = 0

    for img_id in valid_img_ids:
        img_info = images_info[img_id]
        file_name = img_info["file_name"]
        width = img_info["width"]
        height = img_info["height"]

        split = "val" if img_id in val_ids else "train"

        src_img = SRC_IMAGES_DIR / file_name
        if not src_img.exists():
            src_img = SRC_IMAGES_DIR / Path(file_name).name
        if not src_img.exists():
            print(f"Aviso: No se encontró la imagen {file_name} en {SRC_IMAGES_DIR}")
            continue

        dst_img = OUTPUT_DIR / "images" / split / src_img.name
        shutil.copy(src_img, dst_img)

        label_file = OUTPUT_DIR / "labels" / split / f"{src_img.stem}.txt"
        lines = []

        for keypoints, manual_bbox in pair_annotations_for_image(img_to_anns[img_id]):
            xs = [keypoints[i] for i in range(0, len(keypoints), 3) if keypoints[i + 2] > 0]
            ys = [keypoints[i + 1] for i in range(0, len(keypoints), 3) if keypoints[i + 2] > 0]

            if not xs or not ys:
                continue

            if manual_bbox is not None:
                x_min, y_min, bw, bh = manual_bbox
                manual_bbox_count += 1
            else:
                # Respaldo automático si faltara caja manual
                x_min_raw, x_max_raw = min(xs), max(xs)
                y_min_raw, y_max_raw = min(ys), max(ys)
                pad_x = (x_max_raw - x_min_raw) * 0.10
                pad_y = (y_max_raw - y_min_raw) * 0.15

                x_min = max(0, x_min_raw - pad_x)
                y_min = max(0, y_min_raw - pad_y)
                bw = min(width - x_min, (x_max_raw - x_min_raw) + 2 * pad_x)
                bh = min(height - y_min, (y_max_raw - y_min_raw) + 2 * pad_y)
                auto_bbox_count += 1

            # Normalizar bbox a formato YOLO
            x_center = (x_min + bw / 2.0) / width
            y_center = (y_min + bh / 2.0) / height
            w_norm = bw / width
            h_norm = bh / height

            # Normalizar keypoints a formato YOLO
            kpts_str = []
            for i in range(0, len(keypoints), 3):
                kx = keypoints[i] / width
                ky = keypoints[i + 1] / height
                kv = keypoints[i + 2]
                kpts_str.append(f"{kx:.6f} {ky:.6f} {int(kv)}")

            line = f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f} " + " ".join(kpts_str)
            lines.append(line)

        if lines:
            with open(label_file, "w", encoding="utf-8") as lf:
                lf.write("\n".join(lines) + "\n")
            processed_count += 1

    train_count = len(list((OUTPUT_DIR / "images" / "train").glob("*")))
    val_count = len(list((OUTPUT_DIR / "images" / "val").glob("*")))
    print(f"¡Conversión completada! Imágenes procesadas: {processed_count} (train={train_count}, val={val_count})")
    print(f"Cajas manuales usadas: {manual_bbox_count} | Cajas automáticas de respaldo: {auto_bbox_count}")


if __name__ == "__main__":
    main()