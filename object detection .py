import os
import cv2
from ultralytics import YOLO
import math

# Load YOLO model
model = YOLO("/Users/apple/yolov8n.pt")

# Train if dataset exists
if os.path.exists("/Users/apple/dataset.yaml"):
    print("Dataset found. Training started...")

    model.train(
        data="/Users/apple/dataset.yaml",
        epochs=20,
        imgsz=640
    )

    print("Training completed!")

    trained_model = YOLO("/Users/apple/runs/detect/train/weights/best.pt")

    print("Evaluating model...")
    metrics = trained_model.val()

    print("IoU (mAP50):", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)

else:
    print("dataset.yaml not found.")
    print("Using pre-trained model.")
    trained_model = YOLO("/Users/apple/yolov8n.pt")


# Fixed names
fixed_names = ["Rahul", "Amit", "Pooja"]

# Permanent ID -> Name mapping
id_to_name = {}

# Name -> Last position
last_positions = {}

# Open video
cap = cv2.VideoCapture("/Users/apple/Desktop/object_detection/ARL.MP4")

if not cap.isOpened():
    print("Error: Video file not found")
    exit()

print("Starting detection... Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break

    results = trained_model.track(
        source=frame,
        persist=True,
        tracker="botsort.yaml",
        classes=[0]
    )

    output = frame.copy()

    for box in results[0].boxes:
        if box.id is None:
            continue

        track_id = int(box.id[0])

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # If already known, keep same name
        if track_id in id_to_name:
            person_name = id_to_name[track_id]

        else:
            # First 3 people get fixed names
            if len(id_to_name) < 3:
                person_name = fixed_names[len(id_to_name)]
                id_to_name[track_id] = person_name

            else:
                # Reconnect new ID with nearest old person
                min_dist = float("inf")
                matched_name = None

                for name, (px, py) in last_positions.items():
                    dist = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)

                    if dist < min_dist:
                        min_dist = dist
                        matched_name = name

                person_name = matched_name
                id_to_name[track_id] = person_name

        # Update last position
        last_positions[person_name] = (cx, cy)

        # Draw box
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw name
        cv2.putText(
            output,
            person_name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Object Detection + ReID", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()