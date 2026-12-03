from pathlib import Path
import shutil


def main() -> None:
    base_dir = Path(__file__).resolve().parent

    candidatos_exp = [
        base_dir / "runs" / "pose" / "09_medium_tl",
        base_dir / "runs" / "pose" / "runs" / "pose" / "09_medium_tl",
    ]
    exp_dir = next((p for p in candidatos_exp if p.exists()), None)

    if exp_dir is None:
        print("No se encontró la carpeta de 09_medium_tl.")
        return

    destino = base_dir / "runs" / "pose" / "11_revision_labels_pred" / "09_medium_tl"
    destino.mkdir(parents=True, exist_ok=True)

    archivos_interes = [
        "labels.jpg",
        "val_batch0_labels.jpg",
        "val_batch1_labels.jpg",
        "val_batch0_pred.jpg",
        "val_batch1_pred.jpg",
        "results.png",
    ]

    copiados = 0
    for nombre in archivos_interes:
        origen = exp_dir / nombre
        if origen.exists():
            shutil.copy2(origen, destino / nombre)
            print(f"Copiado: {nombre}")
            copiados += 1
        else:
            print(f"No encontrado (puede no haberse generado): {nombre}")

    print(f"\nTotal de archivos reunidos en: {destino} -> {copiados}")
    print("Abre 'val_batch0_labels.jpg' y 'val_batch0_pred.jpg' juntos para comparar etiquetas reales vs predicción.")


if __name__ == "__main__":
    main()