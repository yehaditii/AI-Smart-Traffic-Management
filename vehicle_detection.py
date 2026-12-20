
import cv2
import numpy as np
import onnxruntime as ort

# 1. Load the ONNX model
session = ort.InferenceSession(
    "yolo11n.onnx",
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

# Model input dimensions
MODEL_WIDTH = 640
MODEL_HEIGHT = 480

# COCO vehicle class names
VEHICLES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

CONFIDENCE_THRESHOLD = 0.35
NMS_THRESHOLD = 0.45

# 2. Start webcam
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Vehicle detection started. Press Q to quit.")

while True:

    success, frame = camera.read()

    if not success:
        print("Could not read camera frame.")
        break

    original_height, original_width = frame.shape[:2]

    # 3. Preprocess image
    resized = cv2.resize(
        frame, (MODEL_WIDTH, MODEL_HEIGHT)
    )

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    image = rgb.astype(np.float32) / 255.0

    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)

    # 4. Run YOLO inference
    outputs = session.run(None, {input_name: image})

    predictions = outputs[0][0].T

    boxes = []
    scores = []
    class_ids = []

    # 5. Extract vehicle detections
    for detection in predictions:

        class_scores = detection[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if class_id not in VEHICLES:
            continue

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        center_x, center_y, width, height = detection[:4]

        # Convert center coordinates to top-left coordinates
        x = int((center_x - width / 2) *
                original_width / MODEL_WIDTH)

        y = int((center_y - height / 2) *
                original_height / MODEL_HEIGHT)

        w = int(width * original_width / MODEL_WIDTH)
        h = int(height * original_height / MODEL_HEIGHT)

        boxes.append([x, y, w, h])
        scores.append(confidence)
        class_ids.append(class_id)

    # 6. Apply Non-Maximum Suppression separately per class
    # This removes duplicate overlapping boxes.
    final_indices = []

    for vehicle_class in VEHICLES:

        indices = [
            i for i, cid in enumerate(class_ids)
            if cid == vehicle_class
        ]

        if not indices:
            continue

        class_boxes = [boxes[i] for i in indices]
        class_scores = [scores[i] for i in indices]

        kept = cv2.dnn.NMSBoxes(
            class_boxes,
            class_scores,
            CONFIDENCE_THRESHOLD,
            NMS_THRESHOLD
        )

        if len(kept) > 0:
            final_indices.extend(
                indices[i] for i in np.array(kept).flatten()
            )

    # 7. Draw detection boxes
    vehicle_count = 0

    for i in final_indices:

        x, y, w, h = boxes[i]
        confidence = scores[i]
        vehicle_name = VEHICLES[class_ids[i]]

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        label = f"{vehicle_name}: {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        vehicle_count += 1

    # 8. Display vehicle count
    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("AI Smart Traffic - Vehicle Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
