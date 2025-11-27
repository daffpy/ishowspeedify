from ultralytics import YOLO
import cv2
import numpy as np
import collections

np.set_printoptions(threshold=np.inf)

model = YOLO("yolo11n-seg.pt")
face_model = YOLO("yolov12n-face.pt")
seg_model = YOLO("yolo11l-seg.pt")

img_target = cv2.imread("images/target1.jpeg")
height, width, channels = img_target.shape


pixels_target = img_target.reshape(-1, 3)
results = model(img_target)

img_input = cv2.imread("images/sample2.jpeg")
img_input = cv2.resize(img_input, (width, height), interpolation=cv2.INTER_LINEAR)

cv2.imshow("Input" , img_input)
cv2.imshow("Target" , img_target)

pixels_input = img_input.reshape(-1, 3)

used = np.zeros(len(pixels_input), dtype=bool)

brightness_input = 0.2126*pixels_input[:,2]+0.7152*pixels_input[:,1]+0.0722*pixels_input[:,0]

def bestSimilarityIndex(px_target, brightness_list_input, used_arr):
    diff = np.where(~used_arr,np.abs(px_target - brightness_list_input), np.inf)
    
    best_idx = np.argmin(diff)
    return best_idx

def drawSegmentation():
    for r in results[0]:
        masks = r.masks  # segmentation masks
        if masks is None:
            continue

        for mask in masks.xy:  # get polygon points
            points = mask.astype(int)
            print(points)
            cv2.polylines(img_target, [points], True, (0,255,0), 2)
        mask_matrix = r.masks.data[0].cpu().numpy()
        print(mask_matrix)

    cv2.imshow("YOLOv11 Detection", img_target)
    cv2.waitKey(0)

def getYOLOMask():
    r = results[0]
    mask_matrix = r.masks.data[0].cpu().numpy()
    counts = collections.Counter(mask_matrix.flatten())
    print(counts)
    
    mask_matrix = (mask_matrix > 0.5).astype("uint8")

    H, W = img_target.shape[:2]
    mask_matrix = cv2.resize(mask_matrix, (W, H), interpolation=cv2.INTER_NEAREST)
    mask_matrix = mask_matrix.astype(bool)

    return mask_matrix

def getYOLOFaceMask():
    img = cv2.imread("images/target1.jpeg")
    H, W = img.shape[:2]
    face_results = face_model(img)
    full_mask = np.zeros((H, W), dtype=bool)

    for box in face_results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face_crop = img[y1:y2, x1:x2]

        seg_results = seg_model(face_crop)
        r = seg_results[0]
        masks = r.masks
        if masks is not None:
            mask_matrix = masks.data[0].cpu().numpy()
            mask_matrix = (mask_matrix > 0.5).astype(np.uint8)

            # Resize mask to the face crop size if needed
            mask_matrix = cv2.resize(mask_matrix, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)

            # Place mask into the full-image mask
            full_mask[y1:y2, x1:x2] = mask_matrix
        return full_mask
    
def visualizeYOLOMask():
    mask = getYOLOMask()

    mask_visual = (mask.astype(np.uint8) * 255)

    cv2.imshow("Mask Visualization", mask_visual)
    cv2.waitKey(0)


result_image = img_input.copy()
result_image = cv2.resize(result_image, (width, height))
test = result_image.reshape(-1, 3)

def createSwappedImage():
    mask = getYOLOMask().flatten()
    test = np.zeros_like(pixels_target)

    for i, px in enumerate(pixels_target):
        y = i // width
        x = i % width

        px_brightness = 0.2126*px[2] + 0.7152*px[1] + 0.0722*px[0]
        candidate = bestSimilarityIndex(px_brightness, brightness_input, used)

        if not mask[i]:
            if used[i] == True:
                candidate = bestSimilarityIndex(px_brightness, brightness_input, used)
                used[candidate] = True
                test[i] = pixels_input[candidate]
                continue
            test[i] = img_input[y, x]
            used[i] = True
            continue

        candidate = bestSimilarityIndex(px_brightness, brightness_input, used)
        used[candidate] = True
        test[i] = pixels_input[candidate]

        result_img = test.reshape(height, width, 3)
        cv2.imshow("Swapped", result_img)
        cv2.waitKey(1)

        print(f"used={np.sum(used)}, available={np.sum(~used)}")

    # result_img = test.reshape(height, width, 3)
    # cv2.imshow("Swapped", result_img)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

createSwappedImage()
# visualizeYOLOMask()