import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image 

image = cv2.imread(r"C:\Users\DELL\Documents\VsCode\CV\Logo.png")

cv2.imshow("Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

# Histogram using OpenCV

hist = cv2.calcHist([image],[0],None,[256],[0,256])

# Plot histogram

plt.plot(hist)

plt.title("Histogram (OpenCV)")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.show()






# Color transformation RGB to GRAY
image2 = cv2.imread(r"C:\Users\DELL\Documents\VsCode\CV\Eren.jfif")
rgb = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

plt.figure()

plt.subplot(1,3,1) 
plt.imshow(image2) 
plt.title("BGR") 
plt.axis("off")

plt.subplot(1,3,2) 
plt.imshow(rgb) 
plt.title("RGB")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(gray, cmap = "gray") 
plt.title("GRAY") 
plt.axis("off") 

plt.show()






# Thresholding
ret, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

plt.figure()

plt.imshow(thresh, cmap = "gray")

plt.title("Thresholding")
plt.axis("off")

plt.show()






# Image Negation
negative = cv2.bitwise_not(thresh)
plt.figure()

plt.imshow(negative, cmap = "gray")

plt.title("Negation")
plt.axis("off")

plt.show()






# Contrast Stretching

stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

plt.figure()

plt.imshow(stretched, cmap = "gray")

plt.title("Stretching")
plt.axis("off")

plt.show()






# Histogram Equalization

equalized = cv2.equalizeHist(gray)

plt.hist(equalized.flatten(), bins=256, range=[0,256])

plt.title("Equalized Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Frequency")

plt.show()