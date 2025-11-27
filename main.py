import cv2
import numpy as np
import time

img_target = cv2.imread("images/target1.jpeg")

height, width, channels = img_target.shape

# get Main Focus 
saliency = cv2.saliency.StaticSaliencyFineGrained_create()
(success, saliencyMap) = saliency.computeSaliency(img_target)
saliencyMap = (saliencyMap * 255).astype("uint8")

cv2.imshow("Saliency Map", saliencyMap)

_, mask = cv2.threshold(saliencyMap, 80, 255, cv2.THRESH_BINARY)

cv2.imshow("Saliency Mask", mask)

mask_flat = mask.reshape(-1)

pixels_target = img_target.reshape(-1, 3)
print(pixels_target)

img_input = cv2.imread("images/sample2.jpeg")

pixels_input = img_input.reshape(-1, 3)

result_image = img_input.copy()
test = result_image[:height, :width].reshape(-1, 3)

cv2.imshow("Input" , img_input)
cv2.imshow("Target" , img_target)

def sortBrightness(arr):
    brightness_formula = 0.2126*arr[:,2]+0.7152*arr[:,1]+0.0722*arr[:,0]
    sorted_arr = np.argsort(brightness_formula)
    return sorted_arr

brightness_input = sortBrightness(pixels_input)
sorted_pixels_input = pixels_input[brightness_input]

brightness_target = 0.2126*pixels_target[:,2]+0.7152*pixels_target[:,1]+0.0722*pixels_target[:,0]
brightness_input = 0.2126*pixels_input[:,2]+0.7152*pixels_input[:,1]+0.0722*pixels_input[:,0]

def bestSimilarityIndex(px_target, brightness_list_input, used_arr):
    diff = np.where(~used_arr,np.abs(px_target - brightness_list_input), np.inf)
    
    best_idx = np.argmin(diff)
    return best_idx

sorted_image_input = sorted_pixels_input.reshape(img_input.shape)

used = np.zeros(len(pixels_input), dtype=bool)
# test = np.copy(pixels_input)

i = 0

for px in pixels_target:

    if mask_flat[i] == 0:
        test[i] = pixels_input[i]
        i += 1
        continue
    
    x_target, y_target, z_target = px
    px_brightness = 0.2126*x_target + 0.7152*y_target + 0.0722*z_target

    candidate = bestSimilarityIndex(px_brightness, brightness_input, used)
    used[candidate] = True
    test[i] = pixels_input[candidate]

    print(px_brightness, brightness_input[candidate])
    
    i += 1
    result_image[:height, :width] = test.reshape(height, width, 3)
    cv2.imshow("Input Sorted Image", sorted_image_input)
    cv2.imshow("Result", result_image)
    cv2.waitKey(1)
    
print(used) 

def flipSortedPixel(image):
    return np.flip(image, axis=0)

cv2.waitKey(0)
cv2.destroyAllWindows()
