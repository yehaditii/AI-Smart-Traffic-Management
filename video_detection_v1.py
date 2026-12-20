
import cv2
import numpy as np
import onnxruntime as ort

# ==========================================
# 1. LOAD YOLO11 LARGE MODEL
# ==========================================

options = ort.SessionOptions()

options.graph_optimization_level = (
    ort.GraphOptimizationLevel.ORT_ENABLE_ALL
)

options.intra_op_num_threads = 4

session = ort.InferenceSession(
    "yolo11l.onnx",
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("YOLO11 Large model loaded successfully!")


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

MODEL_WIDTH = 640
MODEL_HEIGHT = 480

VEHICLES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

CONFIDENCE_THRESHOLD = 0.20
NMS_THRESHOLD = 0.45

FRAME_SKIP = 2


# ==========================================
# 3. DIVIDE FRAME INTO FOUR TILES
# ==========================================

def get_tiles(frame):

    height, width = frame.shape[:2]

    mid_x = width // 2
    mid_y = height // 2

    return [
        (frame[0:mid_y, 0:mid_x], 0, 0),
        (frame[0:mid_y, mid_x:width], mid_x, 0),
        (frame[mid_y:height, 0:mid_x], 0, mid_y),
        (frame[mid_y:height, mid_x:width], mid_x, mid_y)
    ]


# ==========================================
# 4. PREPROCESS IMAGE
# ==========================================

def preprocess(tile):

    height, width = tile.shape[:2]

    scale = min(
        MODEL_WIDTH / width,
        MODEL_HEIGHT / height
    )

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        tile,
        (new_width, new_height)
    )

    pad_x = (MODEL_WIDTH - new_width) // 2
    pad_y = (MODEL_HEIGHT - new_height) // 2

    canvas = np.full(
        (MODEL_HEIGHT, MODEL_WIDTH, 3),
        114,
        dtype=np.uint8
    )

    canvas[
        pad_y:pad_y + new_height,
        pad_x:pad_x + new_width
    ] = resized

    rgb = cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2RGB
    )

    image = rgb.astype(np.float32) / 255.0

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    return image, scale, pad_x, pad_y


# ==========================================
# 5. DETECT VEHICLES IN ONE TILE
# ==========================================

def detect_vehicles(tile, offset_x, offset_y):

    image, scale, pad_x, pad_y = preprocess(tile)

    outputs = session.run(
        None,
        {input_name: image}
    )

    predictions = outputs[0][0].T

    boxes = []
    scores = []
    class_ids = []

    tile_height, tile_width = tile.shape[:2]

    for detection in predictions:

        class_scores = detection[4:]

        class_id = int(np.argmax(class_scores))

        confidence = float(
            class_scores[class_id]
        )

        if class_id not in VEHICLES:
            continue

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        center_x, center_y, box_width, box_height = detection[:4]

        # Convert model coordinates to tile coordinates
        x1 = (
            center_x - box_width / 2 - pad_x
        ) / scale

        y1 = (
            center_y - box_height / 2 - pad_y
        ) / scale

        x2 = (
            center_x + box_width / 2 - pad_x
        ) / scale

        y2 = (
            center_y + box_height / 2 - pad_y
        ) / scale

        # Convert to original frame coordinates
        x1 = int(np.clip(x1, 0, tile_width)) + offset_x
        y1 = int(np.clip(y1, 0, tile_height)) + offset_y

        x2 = int(np.clip(x2, 0, tile_width)) + offset_x
        y2 = int(np.clip(y2, 0, tile_height)) + offset_y

        w = x2 - x1
        h = y2 - y1

        if w <= 0 or h <= 0:
            continue

        boxes.append([x1, y1, w, h])
        scores.append(confidence)
        class_ids.append(class_id)

    return boxes, scores, class_ids


# ==========================================
# 6. DETECT ON ALL FOUR TILES
# ==========================================

def run_detection(frame):

    all_boxes = []
    all_scores = []
    all_class_ids = []

    tiles = get_tiles(frame)

    for tile, offset_x, offset_y in tiles:

        boxes, scores, class_ids = detect_vehicles(
            tile,
            offset_x,
            offset_y
        )

        all_boxes.extend(boxes)
        all_scores.extend(scores)
        all_class_ids.extend(class_ids)

    # Remove duplicate detections
    final_indices = []

    for vehicle_class in VEHICLES:

        indices = [
            i for i, cid in enumerate(all_class_ids)
            if cid == vehicle_class
        ]

        if not indices:
            continue

        class_boxes = [
            all_boxes[i] for i in indices
        ]

        class_scores = [
            all_scores[i] for i in indices
        ]

        kept = cv2.dnn.NMSBoxes(
            class_boxes,
            class_scores,
            CONFIDENCE_THRESHOLD,
            NMS_THRESHOLD
        )

        if len(kept) > 0:

            final_indices.extend(
                indices[i]
                for i in np.array(kept).flatten()
            )

    detections = []

    for i in final_indices:

        detections.append((
            all_boxes[i],
            all_scores[i],
            all_class_ids[i]
        ))

    return detections


# ==========================================
# 7. OPEN TRAFFIC VIDEO
# ==========================================

video = cv2.VideoCapture(
    "traffic_video.mp4"
)

if not video.isOpened():

    print("Error: Could not open traffic video.")
    exit()

print("YOLO11 Large tiled detection started.")
print("Press Q to quit.")

frame_number = 0

cached_detections = []


# ==========================================
# 8. MAIN VIDEO PROCESSING LOOP
# ==========================================

while True:

    success, frame = video.read()

    if not success:

        print("Video finished.")
        break

    frame_number += 1

    # Detect on every second frame
    if frame_number % FRAME_SKIP == 0:

        cached_detections = run_detection(frame)

    # Draw cached detections
    vehicle_count = len(cached_detections)

    for box, confidence, class_id in cached_detections:

        x, y, w, h = box

        label = (
            f"{VEHICLES[class_id]}: "
            f"{confidence:.2f}"
        )

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display vehicle count
    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3
    )

    # ======================================
    # 9. RESIZE DISPLAY
    # ======================================

    display_frame = cv2.resize(
        frame,
        (960, 540)
    )

    cv2.imshow(
        "AI Smart Traffic - YOLO11 Large",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# 10. RELEASE RESOURCES
# ==========================================

video.release()

cv2.destroyAllWindows()

print("Traffic detection stopped.")