import cv2
import numpy as np

# Create a dummy video
out = cv2.VideoWriter('dummy.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 2, (320, 240))
for i in range(10):
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    out.write(frame)
out.release()

print("Dummy video created.")

# Try to read it
cap = cv2.VideoCapture('dummy.mp4')
print("Is opened:", cap.isOpened())
ret, frame = cap.read()
print("First frame read:", ret)
if ret:
    print("Frame shape:", frame.shape)
cap.release()
