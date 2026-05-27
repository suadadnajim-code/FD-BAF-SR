#Training ---------------
from Module import TrainConfig, train

cfg = TrainConfig(
    # please chanage the paths to your device's path
    train_dir="/home/sudad/project/Train-352",
    val_dir="/home/sudad/project/VAL-352",
    save_dir="/home/sudad/project/exper-fusing-Frequency-baraches",
    scale=4,
    lr_size=88,
    batch_size=4,
    num_workers=0,
    epochs=100,
)
train(cfg)
