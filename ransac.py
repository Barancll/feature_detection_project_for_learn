import cv2 as cv 
import numpy as np

#Load images
img1 = cv.imread('img/try.png') #cv.IMREAD_GRAYSCALE
img2 = cv.imread('img/try_transformed.jpg') #cv.IMREAD_GRAYSCALE

# Convert images to grayscale
img1_gray = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
img2_gray = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)

#Load ORB Detector
orb = cv.ORB_create()

#Find the keypoints and descriptors with ORB
queryKeypoints, queryDescriptors = orb.detectAndCompute(img1_gray, None)
trainKeypoints, trainDescriptors = orb.detectAndCompute(img2_gray, None)

#Create BFMatcher object
bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=True)

# Find matches
matches = bf.match(queryDescriptors, trainDescriptors)

# Sort them in the order of their distance
matches = sorted(matches, key = lambda x:x.distance)

# Draw first 20 matches
img = cv.drawMatches(img1, queryKeypoints, img2, trainKeypoints, matches[:20], None)
img = cv.resize(img, (1000, 650))

# Prepare data for RANSAC
src_pts = np.float32([ queryKeypoints[m.queryIdx].pt for m in matches ]).reshape(-1,1,2)
dst_pts = np.float32([ trainKeypoints[m.trainIdx].pt for m in matches ]).reshape(-1,1,2)

# Compute Homography using RANSAC
M, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)


cv.imshow('RANSAC Matches', img)
cv.waitKey(0)
cv.imwrite('outputs/ransac_matches.png', img)