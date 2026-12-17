from pathlib import Path

from ultralytics import YOLO, data

model = YOLO("yolo11n.pt")
data_set = Path("data.yaml")

model.train(
    data= str(data_set),
    epochs= 30,
    imgsz= 1000,
    batch = 1,
    device="cpu",
    workers=0,
    project="YOLODemo",
    name = "test_train_yolo"
)