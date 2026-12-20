
import cv2

camera = cv2.VideoCapture(0)

while True:

    success, frame = camera.read()

    if not success:
        break

    # Draw a rectangle
    cv2.rectangle(
        frame,
        (100, 100),
        (400, 300),
        (0, 255, 0),
        3
    )

    # Add text
    cv2.putText(
        frame,
        "Smart Traffic System",
        (100, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Traffic Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
