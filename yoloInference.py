import cv2
from ultralytics import YOLO

# Cargar el modelo YOLOv11n (preentrenado en COCO)
model = YOLO("yolo11x.pt")

# Abrir fuente de video (0 = webcam, o cambia por "video.mp4")
cap = cv2.VideoCapture("/media/DataBase/BasedeDatos/UCF-Crime/Videos/Abuse/Abuse001_x264.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Ejecutar detección
    results = model(frame, imgsz=640, conf=0.35)

    # Dibujar solo personas (id 0 en COCO)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id == 0:  # 0 = person
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("YOLOv11n - Personas", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
