
import cv2

# Open the laptop camera
camera = cv2.VideoCapture(0)

# Check whether camera opened
if not camera.isOpened():
    print("Error: Camera not found")
    exit()

print("Camera started successfully!")

while True:

    # Capture one frame
    success, frame = camera.read()

    if not success:
        print("Unable to read frame")
        break

    # Display the captured frame
    cv2.imshow("Smart Traffic System - Camera", frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera
camera.release()

cv2.destroyAllWindows()
