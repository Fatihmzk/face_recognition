import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_alt2.xml")

overlay = cv2.imread("mask.png", cv2.IMREAD_UNCHANGED)

cap = cv2.VideoCapture(0)

scale = 2.0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))
    
    for (x, y, w, h) in faces:
        new_w = int(w * scale)
        new_h = int(h * scale)

        overlay_resized = cv2.resize(overlay, (new_w, new_h))

        b, g, r, a = cv2.split(overlay_resized)
        mask = cv2.merge((a,a,a))  
        overlay_rgb = cv2.merge((b,g,r))

        x_offset = x - (new_w - w)//2
        y_offset = y - (new_h - h)//2

        if (x_offset < 0 or y_offset < 0 or 
            x_offset+new_w > frame.shape[1] or 
            y_offset+new_h > frame.shape[0]):
            continue

        roi = frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w]

        roi_bg = cv2.bitwise_and(roi, 255 - mask)
        roi_fg = cv2.bitwise_and(overlay_rgb, mask)
        dst = cv2.add(roi_bg, roi_fg)

        frame[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = dst

    cv2.imshow("MBG MANA WOK", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
