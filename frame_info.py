
import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not found")
    exit()

while True:

    success, frame = camera.read()

    if not success:
        break

    # Get frame dimensions
    height, width, channels = frame.shape

    print("Height:", height)
    print("Width:", width)
    print("Channels:", channels)

    cv2.imshow("Frame Information", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
