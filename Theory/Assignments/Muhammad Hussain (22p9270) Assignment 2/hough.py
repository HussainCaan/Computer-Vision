
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import convolve

class HoughLineTransform:
    def __init__(self, rho_resolution=1, theta_resolution=np.pi/180, threshold=100):

        self.rho_resolution = rho_resolution
        self.theta_resolution = theta_resolution
        self.threshold = threshold

    def detect_lines(self, edges):
     
        height, width = edges.shape

        max_rho = int(np.sqrt(height**2 + width**2))

        rhos = np.arange(-max_rho, max_rho + 1, self.rho_resolution)
        thetas = np.arange(0, np.pi, self.theta_resolution)

        accumulator = np.zeros((len(rhos), len(thetas)))

        edge_pixels = np.where(edges > 0)

        for i in range(len(edge_pixels[0])):
            x = edge_pixels[1][i]  
            y = edge_pixels[0][i] 

            for theta_idx, theta in enumerate(thetas):
                rho = x * np.cos(theta) + y * np.sin(theta)

                rho_idx = np.argmin(np.abs(rhos - rho))

                accumulator[rho_idx, theta_idx] += 1

        lines = []
        peaks = np.where(accumulator > self.threshold)

        for i in range(len(peaks[0])):
            rho_idx = peaks[0][i]
            theta_idx = peaks[1][i]

            rho = rhos[rho_idx]
            theta = thetas[theta_idx]
            votes = accumulator[rho_idx, theta_idx]

            lines.append((rho, theta, votes))

        lines.sort(key=lambda x: x[2], reverse=True)

        return lines, accumulator, rhos, thetas

    def draw_lines(self, image, lines, max_lines=10):
 
        if len(image.shape) == 2:
            result = np.stack([image] * 3, axis=-1)
        else:
            result = image.copy()

        height, width = image.shape[:2]

        for i, (rho, theta, votes) in enumerate(lines[:max_lines]):
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho

            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))

            x1 = max(0, min(width-1, x1))
            y1 = max(0, min(height-1, y1))
            x2 = max(0, min(width-1, x2))
            y2 = max(0, min(height-1, y2))

            self._draw_line_bresenham(result, x1, y1, x2, y2, color=(255, 0, 0))

        return result

    def _draw_line_bresenham(self, image, x1, y1, x2, y2, color=(255, 0, 0)):
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        x_step = 1 if x1 < x2 else -1
        y_step = 1 if y1 < y2 else -1
        error = dx - dy

        x, y = x1, y1

        while True:
            if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                if len(image.shape) == 3:
                    image[y, x] = color
                else:
                    image[y, x] = 255

            if x == x2 and y == y2:
                break

            error2 = 2 * error
            if error2 > -dy:
                error -= dy
                x += x_step
            if error2 < dx:
                error += dx
                y += y_step

def test_hough():
    test_img = np.zeros((200, 200))

    test_img[50:150, 100] = 255  
    test_img[100, 50:150] = 255  

    for i in range(100):
        if 50 + i < 200 and 50 + i < 200:
            test_img[50 + i, 50 + i] = 255

    hough = HoughLineTransform(threshold=50)
    lines, accumulator, rhos, thetas = hough.detect_lines(test_img)
    result = hough.draw_lines(test_img, lines)

    print(f"Detected {len(lines)} lines")
    for i, (rho, theta, votes) in enumerate(lines[:5]):
        print(f"Line {i+1}: rho={rho:.2f}, theta={theta:.2f} rad, votes={votes}")

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(test_img, cmap='gray')
    plt.title('Original Edges')
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(accumulator, cmap='hot', extent=[0, np.pi, -len(rhos)//2, len(rhos)//2])
    plt.title('Hough Space')
    plt.xlabel('Theta (radians)')
    plt.ylabel('Rho (pixels)')

    plt.subplot(1, 3, 3)
    plt.imshow(result)
    plt.title('Detected Lines')
    plt.axis('off')

    plt.tight_layout()
    plt.savefig('hough_test.png')
    plt.show()

if __name__ == "__main__":
    test_hough()
