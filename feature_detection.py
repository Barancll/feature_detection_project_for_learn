import numpy as np
import cv2 as cv 

img = cv.imread('img/try.png')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) 
sift = cv.SIFT_create() # Start Sift Algorithm 
#kp = sift.detect(gray, None) # Find keypoints only
keypoints, descriptors = sift.detectAndCompute(gray, None) # Find and compute keypoints and descriptors (For Matching)
img = cv.drawKeypoints(gray, keypoints, img)
cv.imwrite('outputs/sift_keypoints.png', img)