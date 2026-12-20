
import cv2

video = cv2.VideoCapture("traffic_video.mp4")

if not video.isOpened():
    print("Cannot open video")
else:
    width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = video.get(cv2.CAP_PROP_FPS)
    frames = video.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = frames / fps if fps > 0 else 0

    print("Video width:", int(width))
    print("Video height:", int(height))
    print("FPS:", fps)
    print("Total frames:", int(frames))
    print("Duration:", round(duration, 2), "seconds")

video.release()
