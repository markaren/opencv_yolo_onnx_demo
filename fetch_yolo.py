
from ultralytics import YOLO

model_names = ['yolov8n', 'yolo11n', 'yolo12n']

for model_name in model_names:
    model = YOLO(f'data/{model_name}.pt')
    model.export(format='onnx', opset=12, imgsz=640, dynamic=False, simplify=True)
