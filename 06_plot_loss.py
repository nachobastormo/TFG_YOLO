from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def smooth_series(series: pd.Series, weight: float = 0.6) -> list[float]:
    clean = series.dropna()
    if clean.empty:
        return []
    smoothed = []
    last = float(clean.iloc[0])
    for val in clean:
        last = last * weight + (1.0 - weight) * float(val)
        smoothed.append(last)
    return smoothed


def plot_losses(csv_path: Path, out_path: Path, title_prefix: str) -> None:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else pd.Series(range(1, len(df) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"{title_prefix} — Evolución de Loss", fontsize=13, fontweight="bold")

    # 1. Pose loss (train vs val)
    if "train/pose_loss" in df.columns:
        s_tr_pose = df["train/pose_loss"].dropna()
        axes[0].plot(
            epochs.loc[s_tr_pose.index],
            s_tr_pose,
            alpha=0.35,
            color="#e6550d",
            label="Train Pose (raw)",
        )
        axes[0].plot(
            epochs.loc[s_tr_pose.index],
            smooth_series(s_tr_pose),
            color="#e6550d",
            linewidth=2,
            label="Train Pose (smooth)",
        )

    if "val/pose_loss" in df.columns:
        s_va_pose = df["val/pose_loss"].dropna()
        axes[0].plot(
            epochs.loc[s_va_pose.index],
            s_va_pose,
            alpha=0.35,
            color="#1f77b4",
            label="Val Pose (raw)",
        )
        axes[0].plot(
            epochs.loc[s_va_pose.index],
            smooth_series(s_va_pose),
            color="#1f77b4",
            linewidth=2,
            label="Val Pose (smooth)",
        )

    axes[0].set_title("Pose Loss (Train vs Val)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Pose Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # 2. Box loss (train vs val)
    if "train/box_loss" in df.columns:
        s_tr_box = df["train/box_loss"].dropna()
        axes[1].plot(
            epochs.loc[s_tr_box.index],
            s_tr_box,
            alpha=0.35,
            color="#e6550d",
            label="Train Box (raw)",
        )
        axes[1].plot(
            epochs.loc[s_tr_box.index],
            smooth_series(s_tr_box),
            color="#e6550d",
            linewidth=2,
            label="Train Box (smooth)",
        )

    if "val/box_loss" in df.columns:
        s_va_box = df["val/box_loss"].dropna()
        axes[1].plot(
            epochs.loc[s_va_box.index],
            s_va_box,
            alpha=0.35,
            color="#1f77b4",
            label="Val Box (raw)",
        )
        axes[1].plot(
            epochs.loc[s_va_box.index],
            smooth_series(s_va_box),
            color="#1f77b4",
            linewidth=2,
            label="Val Box (smooth)",
        )

    axes[1].set_title("Box Loss (Train vs Val)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Box Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Guardada gráfica en: {out_path}")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "runs" / "pose" / "07_graficas_loss"

    experimentos = [
        (
            "04_small_scratch",
            out_dir / "06_loss_04_small_scratch.png",
            "04 Small Scratch",
        ),
        (
            "05_small_tl",
            out_dir / "06_loss_05_small_tl.png",
            "05 Small TL",
        ),
        (
            "08_medium_scratch",
            out_dir / "06_loss_08_medium_scratch.png",
            "08 Medium Scratch",
        ),
        (
            "09_medium_tl",
            out_dir / "06_loss_09_medium_tl.png",
            "09 Medium TL",
        ),
    ]

    for carpeta_exp, out_p, titulo in experimentos:
        candidatos = [
            base_dir / "runs" / "pose" / carpeta_exp / "results.csv",
            base_dir / "runs" / "pose" / "runs" / "pose" / carpeta_exp / "results.csv",
        ]
        csv_p = next((p for p in candidatos if p.exists()), None)

        if csv_p is not None:
            plot_losses(csv_p, out_p, titulo)
        else:
            print(f"Omitido {carpeta_exp}: no se encontró results.csv todavía.")


if __name__ == "__main__":
    main()