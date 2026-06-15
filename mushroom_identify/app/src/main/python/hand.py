import cv2
import numpy as np
import math

bg_gray = None
bg_count = 0
BG_LEARN_FRAMES = 30


def count_fingers(contour):
    hull_indices = cv2.convexHull(contour, returnPoints=False)

    if hull_indices is None or len(hull_indices) < 4:
        return 0

    defects = cv2.convexityDefects(contour, hull_indices)

    if defects is None:
        return 0

    defects_count = 0

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]

        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)

        if b == 0 or c == 0:
            continue

        angle = math.degrees(math.acos(
            max(-1, min(1, (b*b + c*c - a*a) / (2*b*c)))
        ))

        # angle 越小越像手指間縫隙
        # d 是 convexity defect 深度，Android OpenCV 會放大 256 倍
        if angle < 80 and d > 5000:
            defects_count += 1

    return defects_count + 1


def classify_gesture(finger_count, contour_area, hull_area):
    if hull_area <= 0:
        return "Unknown"

    solidity = contour_area / hull_area

    # 石頭：輪廓接近凸包，凹陷少，solidity 高
    if finger_count <= 1 or solidity > 0.88:
        return "Rock"

    # 剪刀：通常 2 根手指
    if finger_count == 2:
        return "Scissors"

    # 布：通常 4~5 根手指
    if finger_count >= 4:
        return "Paper"

    return "Unknown"


def rps_from_image_bytes(image_bytes):
    global bg_gray, bg_count

    data = np.frombuffer(bytes(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if img is None:
        raise RuntimeError("cv2.imdecode failed")

    img = cv2.flip(img, 1)
    h, w = img.shape[:2]

    # ROI：只偵測中間區域
    x1, y1 = int(w * 0.18), int(h * 0.15)
    x2, y2 = int(w * 0.82), int(h * 0.90)

    roi = img[y1:y2, x1:x2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    # 前 30 幀建立背景
    if bg_gray is None:
        bg_gray = gray.copy().astype("float")
        bg_count = 1
        status = "Learning BG"
    elif bg_count < BG_LEARN_FRAMES:
        cv2.accumulateWeighted(gray, bg_gray, 0.2)
        bg_count += 1
        status = f"Learning BG {bg_count}/{BG_LEARN_FRAMES}"
    else:
        status = "Detecting"

    gesture = "No hand"
    finger_count = 0

    if bg_count >= BG_LEARN_FRAMES:
        background = cv2.convertScaleAbs(bg_gray)

        # 背景差分
        diff = cv2.absdiff(background, gray)

        # 門檻值：可調 25~45
        _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)

            # 面積門檻，手太小會不偵測
            if area > 1500:
                cv2.drawContours(roi, [cnt], -1, (0, 255, 0), 2)

                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)

                cv2.drawContours(roi, [hull], -1, (255, 0, 0), 2)

                finger_count = count_fingers(cnt)
                gesture = classify_gesture(finger_count, area, hull_area)

                # 畫出 mask 小視窗，方便你錄影證明流程
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                mh, mw = mask_bgr.shape[:2]
                small_mask = cv2.resize(mask_bgr, (int(mw * 0.35), int(mh * 0.35)))

                sh, sw = small_mask.shape[:2]
                img[10:10+sh, w-sw-10:w-10] = small_mask

    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 3)

    cv2.putText(img, f"Gesture: {gesture}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.putText(img, f"Fingers: {finger_count}", (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

    cv2.putText(img, status, (30, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    ok, buf = cv2.imencode(".png", img)

    if not ok:
        raise RuntimeError("cv2.imencode failed")

    return buf.tobytes()