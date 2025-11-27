from ultralytics import YOLO
import cv2
import collections

face_model = YOLO("yolov12n-face.pt")
seg_model = YOLO("yolo11l-seg.pt")

img = cv2.imread("images/target1.jpeg")

face_results = face_model(img)

for box in face_results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    face_crop = img[y1:y2, x1:x2]

    seg_results = seg_model(face_crop)
    
    for r in seg_results:
        masks = r.masks
        if masks is not None:
            for mask in masks.xy:
                points = mask.astype(int)
                points[:, 0] += x1 
                points[:, 1] += y1 
                cv2.polylines(img, [points], True, (0,0,255), 2)
            mask_matrix = masks.data[0].cpu().numpy()
            print(collections.Counter(mask_matrix.flatten()))


    conf = float(box.conf[0])

    cv2.putText(img, "", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

cv2.imshow("Faces", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
