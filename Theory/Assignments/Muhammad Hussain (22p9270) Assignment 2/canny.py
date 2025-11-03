
import numpy as np
from scipy.ndimage import gaussian_filter, convolve
from PIL import Image
import matplotlib.pyplot as plt

class CannyEdgeDetector:
    def __init__(self, low_threshold=50, high_threshold=150, sigma=1.0):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.sigma = sigma

    def gaussian_blur(self, image):
        return gaussian_filter(image.astype(np.float32), sigma=self.sigma)

    def sobel_filters(self, image):
        sobel_x = np.array([[-1, 0, 1], 
                           [-2, 0, 2], 
                           [-1, 0, 1]])
        sobel_y = np.array([[-1, -2, -1], 
                           [0, 0, 0], 
                           [1, 2, 1]])

        # Apply convolution
        grad_x = convolve(image, sobel_x)
        grad_y = convolve(image, sobel_y)

        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        direction = np.arctan2(grad_y, grad_x)

        return magnitude, direction

    def non_maximum_suppression(self, magnitude, direction):
        height, width = magnitude.shape
        suppressed = np.zeros_like(magnitude)

        angle = direction * 180.0 / np.pi
        angle[angle < 0] += 180

        for i in range(1, height-1):
            for j in range(1, width-1):
                try:
                    q = 255
                    r = 255

                    if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                        q = magnitude[i, j+1]
                        r = magnitude[i, j-1]

                    elif (22.5 <= angle[i,j] < 67.5):
                        q = magnitude[i+1, j-1]
                        r = magnitude[i-1, j+1]

                    elif (67.5 <= angle[i,j] < 112.5):
                        q = magnitude[i+1, j]
                        r = magnitude[i-1, j]

                    elif (112.5 <= angle[i,j] < 157.5):
                        q = magnitude[i-1, j-1]
                        r = magnitude[i+1, j+1]

                    if (magnitude[i,j] >= q) and (magnitude[i,j] >= r):
                        suppressed[i,j] = magnitude[i,j]
                    else:
                        suppressed[i,j] = 0

                except IndexError:
                    pass

        return suppressed

    def double_threshold(self, image):
        high_threshold = self.high_threshold
        low_threshold = self.low_threshold

        strong = 255
        weak = 25

        strong_i, strong_j = np.where(image >= high_threshold)
        zeros_i, zeros_j = np.where(image < low_threshold)
        weak_i, weak_j = np.where((image <= high_threshold) & (image >= low_threshold))

        result = np.zeros_like(image)
        result[strong_i, strong_j] = strong
        result[weak_i, weak_j] = weak

        return result

    def edge_tracking(self, image):
        height, width = image.shape
        strong = 255
        weak = 25

        for i in range(1, height-1):
            for j in range(1, width-1):
                if image[i,j] == weak:
                    try:
                        if ((image[i+1, j-1] == strong) or (image[i+1, j] == strong) or 
                            (image[i+1, j+1] == strong) or (image[i, j-1] == strong) or 
                            (image[i, j+1] == strong) or (image[i-1, j-1] == strong) or 
                            (image[i-1, j] == strong) or (image[i-1, j+1] == strong)):
                            image[i, j] = strong
                        else:
                            image[i, j] = 0
                    except IndexError:
                        pass

        return image

    def detect_edges(self, image):
        if len(image.shape) == 3:
            image = np.mean(image, axis=2)

        blurred = self.gaussian_blur(image)

        magnitude, direction = self.sobel_filters(blurred)

        suppressed = self.non_maximum_suppression(magnitude, direction)

        thresholded = self.double_threshold(suppressed)

        edges = self.edge_tracking(thresholded)

        return edges

def test_canny():
    test_img = np.array(Image.open("road.png")) 

    canny = CannyEdgeDetector(low_threshold=30, high_threshold=80, sigma=1.0)
    edges = canny.detect_edges(test_img)

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(test_img, cmap='gray')
    plt.title('canny Image')
    plt.axis('off')


    plt.tight_layout()
    plt.savefig('canny_test.png')
    plt.show()

if __name__ == "__main__":
    test_canny()
