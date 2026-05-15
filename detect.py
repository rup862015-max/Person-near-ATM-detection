import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# HD webcam quality
cap.set(3, 1280)
cap.set(4, 720)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Run AI detection
    results = model(frame, conf=0.6)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("ATM AI Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()