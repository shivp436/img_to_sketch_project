import cv2
import numpy as np
import sys

args = sys.argv
if len(args)<=1:
    print("No Image Path Provided")
    exit()

img_path = args[1]

# load the image
image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if image is None:
    print("Failed to load image.")

# invert the image (255-value) for each pixel
invert_img = cv2.bitwise_not(image)

# sketch image = divide grayscale by inverted
sketch_img = cv2.divide(image, invert_img, scale=256)

cv2.imshow('Sketch', sketch_img)
cv2.waitKey(0)  # Waits for a key press
cv2.destroyAllWindows()  # Closes the window
