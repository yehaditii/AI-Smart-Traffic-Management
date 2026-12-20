
import cv2
import numpy as np
import onnxruntime as ort
import supervision as sv
from trackers import ByteTrackTracker
import time

# ==========================================
# 1. LOAD YOLO11 MODEL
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

print("YOLO11 model loaded!")

# ==========================================
# 2. DETECTION SETTINGS
# ==========================================

MODEL_WIDTH = 640
MODEL_HEIGHT = 480

VEHICLES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

CONFIDENCE_THRESHOLD = 0.18
NMS_THRESHOLD = 0.45
FRAME_SKIP = 2

# ==========================================
# 3. ROAD REGION SETTINGS
# ==========================================

REFERENCE_WIDTH = 1200
REFERENCE_HEIGHT = 675

LOW_LIMIT = 4
MEDIUM_LIMIT = 10

# These polygons are approximate, based on
# the traffic-video screenshot.
# They cover the incoming road approaches,
# leaving the central junction mostly excluded.

ROAD_ROIS = {

    "LEFT": [
        (0, 345),
        (460, 345),
        (520, 375),
        (540, 430),
        (520, 510),
        (460, 530),
        (0, 530)
    ],

    "TOP": [
        (550, 0),
        (850, 0),
        (850, 285),
        (820, 325),
        (780, 345),
        (620, 345),
        (570, 315),
        (550, 285)
    ],

    "RIGHT": [
        (850, 335),
        (1200, 335),
        (1200, 535),
        (870, 535),
        (825, 500),
        (805, 440),
        (820, 380)
    ],

    "BOTTOM": [
        (600, 540),
        (850, 540),
        (850, 675),
        (600, 675)
    ]
}

# ==========================================
# 4. INITIALISE TRACKER
# ==========================================

tracker = ByteTrackTracker()

print("ByteTrack initialised!")

# ==========================================
# 5. GET OVERLAPPING IMAGE TILES
# ==========================================

def get_tiles(frame):

    height, width = frame.shape[:2]

    mid_x = width // 2
    mid_y = height // 2

    overlap = 0.05

    overlap_x = int(mid_x * overlap)
    overlap_y = int(mid_y * overlap)

    return [
        (
            frame[0:mid_y + overlap_y,
                  0:mid_x + overlap_x],
            0, 0
        ),

        (
            frame[0:mid_y + overlap_y,
                  mid_x - overlap_x:width],
            mid_x - overlap_x, 0
        ),

        (
            frame[mid_y - overlap_y:height,
                  0:mid_x + overlap_x],
            0, mid_y - overlap_y
        ),

        (
            frame[mid_y - overlap_y:height,
                  mid_x - overlap_x:width],
            mid_x - overlap_x,
            mid_y - overlap_y
        )
    ]

# ==========================================
# 6. PREPROCESS IMAGE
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
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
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
    image = np.transpose(image, (2, 0, 1))
    image = np.expand_dims(image, axis=0)

    return image, scale, pad_x, pad_y

# ==========================================
# 7. DETECT VEHICLES IN A TILE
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
        confidence = float(class_scores[class_id])

        if class_id not in VEHICLES:
            continue

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        center_x, center_y, box_width, box_height = detection[:4]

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

        x1 = int(np.clip(x1, 0, tile_width)) + offset_x
        y1 = int(np.clip(y1, 0, tile_height)) + offset_y

        x2 = int(np.clip(x2, 0, tile_width)) + offset_x
        y2 = int(np.clip(y2, 0, tile_height)) + offset_y

        if x2 <= x1 or y2 <= y1:
            continue

        boxes.append([
            x1, y1, x2 - x1, y2 - y1
        ])

        scores.append(confidence)
        class_ids.append(class_id)

    return boxes, scores, class_ids

# ==========================================
# 8. RUN DETECTION ON ALL TILES
# ==========================================

def run_detection(frame):

    all_boxes = []
    all_scores = []
    all_class_ids = []

    for tile, offset_x, offset_y in get_tiles(frame):

        boxes, scores, class_ids = detect_vehicles(
            tile,
            offset_x,
            offset_y
        )

        all_boxes.extend(boxes)
        all_scores.extend(scores)
        all_class_ids.extend(class_ids)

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

    return [
        (
            all_boxes[i],
            all_scores[i],
            all_class_ids[i]
        )
        for i in final_indices
    ]

# ==========================================
# 9. UPDATE BYTE TRACKER
# ==========================================

def update_tracker(detections):

    if not detections:

        supervision_detections = sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            class_id=np.empty((0,), dtype=int)
        )

    else:

        xyxy = []
        confidences = []
        class_ids = []

        for box, confidence, class_id in detections:

            x, y, w, h = box

            xyxy.append([
                x, y, x + w, y + h
            ])

            confidences.append(confidence)
            class_ids.append(class_id)

        supervision_detections = sv.Detections(
            xyxy=np.array(xyxy, dtype=np.float32),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int)
        )

    tracked = tracker.update(supervision_detections)

    if tracked.tracker_id is not None:

        tracked = tracked[
            tracked.tracker_id != -1
        ]

    return tracked

# ==========================================
# 10. CREATE SCALED ROAD POLYGONS
# ==========================================

def create_road_polygons(width, height):

    polygons = {}

    scale_x = width / REFERENCE_WIDTH
    scale_y = height / REFERENCE_HEIGHT

    for road, points in ROAD_ROIS.items():

        scaled_points = [
            (
                int(x * scale_x),
                int(y * scale_y)
            )
            for x, y in points
        ]

        polygons[road] = np.array(
            scaled_points,
            dtype=np.int32
        )

    return polygons

# ==========================================
# 11. CALCULATE ROAD VEHICLE COUNTS
# ==========================================

def calculate_road_density(tracked, polygons):

    road_ids = {
        road: set() for road in ROAD_ROIS
    }

    if tracked is None:
        return road_ids

    if tracked.tracker_id is None:
        return road_ids

    for box, track_id in zip(
        tracked.xyxy,
        tracked.tracker_id
    ):

        x1, y1, x2, y2 = box

        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        for road, polygon in polygons.items():

            inside = cv2.pointPolygonTest(
                polygon,
                (center_x, center_y),
                False
            )

            if inside >= 0:

                road_ids[road].add(int(track_id))
                break

    return road_ids

# ==========================================
# 12. CLASSIFY TRAFFIC DENSITY
# ==========================================

def get_density(count):

    if count <= LOW_LIMIT:
        return "LOW"

    elif count <= MEDIUM_LIMIT:
        return "MEDIUM"

    return "HIGH"

# ==========================================
# 13. DRAW ROAD REGIONS
# ==========================================

def draw_road_information(frame, polygons, road_ids):

    road_counts = {}

    label_positions = {
        "LEFT": (20, 160),
        "TOP": (frame.shape[1] - 330, 160),
        "RIGHT": (frame.shape[1] - 330, 200),
        "BOTTOM": (20, frame.shape[0] - 80)
    }

    for road, polygon in polygons.items():

        count = len(road_ids[road])
        density = get_density(count)

        road_counts[road] = count

        cv2.polylines(
            frame,
            [polygon],
            True,
            (255, 255, 0),
            3
        )

        x, y = label_positions[road]

        label = f"{road}: {count} | {density}"

        cv2.putText(
            frame,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    return road_counts

# ==========================================
# 14. OPEN VIDEO
# ==========================================

video = cv2.VideoCapture("traffic_video.mp4")

if not video.isOpened():

    print("ERROR: Could not open traffic video.")
    raise SystemExit

print("AI Smart Traffic Control System started!")
print("YOLO11 + ByteTrack + Road Density")
print("Press Q to quit.")

frame_number = 0
cached_tracks = None

cached_road_ids = {
    road: set() for road in ROAD_ROIS
}

road_polygons = None

previous_time = time.perf_counter()
display_fps = 0

# ==========================================
# 15. MAIN PROCESSING LOOP
# ==========================================

while True:

    success, frame = video.read()

    if not success:
        print("Video finished.")
        break

    frame_number += 1

    frame_height, frame_width = frame.shape[:2]

    if road_polygons is None:

        road_polygons = create_road_polygons(
            frame_width,
            frame_height
        )

    if frame_number % FRAME_SKIP == 0:

        detections = run_detection(frame)

        cached_tracks = update_tracker(detections)

        cached_road_ids = calculate_road_density(
            cached_tracks,
            road_polygons
        )

    vehicle_count = (
        len(cached_tracks)
        if cached_tracks is not None
        else 0
    )

    # Draw tracked vehicles

    if cached_tracks is not None:

        for i in range(len(cached_tracks)):

            x1, y1, x2, y2 = (
                cached_tracks.xyxy[i].astype(int)
            )

            class_id = int(cached_tracks.class_id[i])
            track_id = int(cached_tracks.tracker_id[i])
            confidence = float(cached_tracks.confidence[i])

            vehicle_name = VEHICLES.get(
                class_id, "Vehicle"
            )

            label = (
                f"ID {track_id} | {vehicle_name} "
                f"| {confidence:.2f}"
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    # Draw road regions and density

    road_counts = draw_road_information(
        frame,
        road_polygons,
        cached_road_ids
    )

    # Calculate display FPS

    current_time = time.perf_counter()
    elapsed = current_time - previous_time

    if elapsed > 0:

        current_fps = 1.0 / elapsed

        display_fps = (
            0.9 * display_fps +
            0.1 * current_fps
        )

    previous_time = current_time

    # Display system information

    cv2.putText(
        frame,
        f"Tracked Vehicles: {vehicle_count}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 255),
        3
    )

    cv2.putText(
        frame,
        f"FPS: {display_fps:.1f}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "YOLO11 + ByteTrack + Road Density",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    display_frame = cv2.resize(
        frame,
        (960, 540),
        interpolation=cv2.INTER_LINEAR
    )

    cv2.imshow(
        "AI Smart Traffic Control System",
        display_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# 16. RELEASE RESOURCES
# ==========================================

video.release()
cv2.destroyAllWindows()

print("Traffic detection stopped.")