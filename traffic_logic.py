
# AI Smart Traffic Control System
# Stage 2: Adaptive Traffic Timing

MIN_GREEN_TIME = 10
MAX_GREEN_TIME = 60
TIME_PER_VEHICLE = 2


def calculate_green_time(vehicle_count):

    if vehicle_count < 0:
        raise ValueError("Vehicle count cannot be negative")

    green_time = (
        MIN_GREEN_TIME +
        vehicle_count * TIME_PER_VEHICLE
    )

    green_time = min(green_time, MAX_GREEN_TIME)

    return green_time


# Test the traffic algorithm

test_vehicle_counts = [0, 5, 10, 15, 25, 30]

print("\nAI SMART TRAFFIC CONTROL SYSTEM")
print("--------------------------------")

for count in test_vehicle_counts:

    green_time = calculate_green_time(count)

    print(
        f"Vehicles: {count:2d} | "
        f"Green Time: {green_time} seconds"
    )
