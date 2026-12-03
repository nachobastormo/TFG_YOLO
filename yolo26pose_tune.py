import os
import ray
import wandb
from ultralytics import YOLO
from ray import tune

os.environ["WANDB_MODE"] = "online"

def train_tunas():
    if ray.is_initialized():
        ray.shutdown()

    ray.init(
        num_gpus=1,
        runtime_env={"env_vars": {"CUDA_VISIBLE_DEVICES": "0"}}
    )

    model = YOLO("yolo26l-pose.pt")

    search_space = {
        "lr0": tune.uniform(1e-4, 1e-2),
        "lrf": tune.uniform(0.01, 0.1),
        "momentum": tune.uniform(0.85, 0.95),
        "weight_decay": tune.uniform(0.0001, 0.001),
        "box": tune.uniform(5.0, 10.0),
        "cls": tune.uniform(0.5, 1.5),
        "hsv_h": tune.uniform(0.0, 0.05),
        "hsv_s": tune.uniform(0.0, 0.4),
        "hsv_v": tune.uniform(0.0, 0.4),
        "degrees": tune.uniform(0.0, 30.0),
        "translate": tune.uniform(0.0, 0.1),
        "scale": tune.uniform(0.2, 0.8),
        "flipud": tune.uniform(0.0, 0.5),
        "mosaic": tune.uniform(0.6, 1.0),
        "mixup": tune.uniform(0.0, 0.3),
        "pose": tune.uniform(8.0, 16.0),  # peso loss keypoints (default YOLO: 12.0)
        "kobj": tune.uniform(1.0, 4.0),   # peso objectness de keypoints (default: 2.0)
    }

    wandb.init(
        project="tunas-yolo26",
        name="tune-yolo26l-pose",
        config=search_space
    )

    model.tune(
        data=r"C:\Users\acustuna\Documents\DATASETS ATUNES\lateral_manual_y_sintetico_pose.yaml",
        epochs=30,
        patience=10,
        iterations=100,
        optimizer="MuSGD",
        space=search_space,
        plots=False,
        save=False,
        val=True,
        use_ray=True,
        imgsz=640,
        batch=8,
        workers=0,
        device=0,
        resume=True,
        cache=False
    )

    wandb.finish()

if __name__ == "__main__":
    train_tunas()