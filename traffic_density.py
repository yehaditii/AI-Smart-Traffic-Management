
import cv2
import numpy as np


# ==========================================
# 1. TRAFFIC DENSITY CONFIGURATION
# ==========================================

DENSITY_THRESHOLDS = {
    "LOW": 4,
    "MEDIUM": 10
}

ZONES = [
    "TOP-LEFT",
    "TOP-RIGHT",
    "BOTTOM-LEFT",
    "BOTTOM-RIGHT"
]


# ==========================================
# 2. CALCULATE VEHICLE DENSITY
# ==========================================

def get_density(vehicle_count):

    if vehicle_count <= DENSITY_THRESHOLDS["LOW"]:
        return "LOW"

    elif vehicle_count <= DENSITY_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"

    else:
        return "HIGH"


# ==========================================
# 3. ASSIGN VEHICLES TO ZONES
# ==========================================

def calculate_zone_density(tracked_detections, frame_width, frame_height):

    zone_counts = {
        zone: 0 for zone in ZONES
    }

    zone_vehicle_ids = {
        zone: set() for zone in ZONES
    }

    mid_x = frame_width // 2
    mid_y = frame_height // 2

    if tracked_detections is None:
        return zone_counts, zone_vehicle_ids

    if tracked_detections.tracker_id is None:
        return zone_counts, zone_vehicle_ids

    for box, track_id in zip(
        tracked_detections.xyxy,
        tracked_detections.tracker_id
    ):

        x1, y1, x2, y2 = box

        # Find centre of vehicle bounding box

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Determine zone

        if center_y < mid_y:

            if center_x < mid_x:
                zone = "TOP-LEFT"
            else:
                zone = "TOP-RIGHT"

        else:

            if center_x < mid_x:
                zone = "BOTTOM-LEFT"
            else:
                zone = "BOTTOM-RIGHT"

        zone_vehicle_ids[zone].add(int(track_id))

    # Count unique tracked vehicles in each zone

    for zone in ZONES:
        zone_counts[zone] = len(zone_vehicle_ids[zone])

    return zone_counts, zone_vehicle_ids


# ==========================================
# 4. DISPLAY DENSITY INFORMATION
# ==========================================

def draw_density_information(frame, zone_counts):

    height, width = frame.shape[:2]

    mid_x = width // 2
    mid_y = height // 2

    # Draw zone boundaries

    cv2.line(
        frame,
        (mid_x, 0),
        (mid_x, height),
        (255, 255, 0),
        2
    )

    cv2.line(
        frame,
        (0, mid_y),
        (width, mid_y),
        (255, 255, 0),
        2
    )

    zone_positions = {
        "TOP-LEFT": (20, 160),
        "TOP-RIGHT": (mid_x + 20, 160),
        "BOTTOM-LEFT": (20, mid_y + 50),
        "BOTTOM-RIGHT": (mid_x + 20, mid_y + 50)
    }

    for zone, count in zone_counts.items():

        density = get_density(count)

        label = f"{zone}: {count} vehicles | {density}"

        x, y = zone_positions[zone]

        cv2.putText(
            frame,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    return frame


# ==========================================
# 5. TEST THE DENSITY MODULE
# ==========================================

if __name__ == "__main__":

    print("\nAI SMART TRAFFIC CONTROL SYSTEM")
    print("TRAFFIC DENSITY TEST")
    print("--------------------------------")

    test_counts = [2, 5, 8, 12, 15]

    for count in test_counts:

        density = get_density(count)

        print(
            f"Vehicles: {count:2d} | "
            f"Traffic Density: {density}"
        )

    print("\nModule test completed!")
