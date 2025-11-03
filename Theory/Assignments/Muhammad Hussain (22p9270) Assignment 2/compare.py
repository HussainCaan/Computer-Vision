import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2

from canny import CannyEdgeDetector
from hough import HoughLineTransform

class ImageProcessor:
    def __init__(self):
        self.canny_params = {
            'low_threshold': 50,
            'high_threshold': 150,
            'sigma': 1.0
        }
        self.hough_params = {
            'rho_resolution': 1,
            'theta_resolution': np.pi/180,
            'threshold': 100
        }

    def load_and_preprocess_images(self):
        images = {}
        try:
            img = np.array(Image.open('road.png').convert('L'))
            images['road'] = img
            print("Loaded road.png")
        except:
            print("Could not load road.png")
        return images

    def compare_canny_methods(self, images):
        results = {}
        our_canny = CannyEdgeDetector(
            low_threshold=self.canny_params['low_threshold'],
            high_threshold=self.canny_params['high_threshold'],
            sigma=self.canny_params['sigma']
        )
        for img_name, img in images.items():
            print(f"Processing {img_name} with Canny...")
            our_edges = our_canny.detect_edges(img)
            cv_edges = cv2.Canny(img.astype(np.uint8),
                                 self.canny_params['low_threshold'],
                                 self.canny_params['high_threshold'])
            results[img_name] = {
                'original': img,
                'our_canny': our_edges,
                'cv_canny': cv_edges
            }
        return results

    def compare_hough_methods(self, canny_results):
        results = {}
        our_hough = HoughLineTransform(
            rho_resolution=self.hough_params['rho_resolution'],
            theta_resolution=self.hough_params['theta_resolution'],
            threshold=self.hough_params['threshold']
        )
        for img_name, canny_data in canny_results.items():
            print(f"Processing {img_name} with Hough...")
            edges = canny_data['our_canny']
            our_lines, our_accumulator, rhos, thetas = our_hough.detect_lines(edges)
            our_result = our_hough.draw_lines(canny_data['original'], our_lines, max_lines=10)

            # OpenCV Hough
            cv_edges = canny_data['cv_canny']
            lines = cv2.HoughLines(cv_edges, 1, np.pi/180, self.hough_params['threshold'])
            cv_result = self._draw_cv_lines(canny_data['original'], lines)

            results[img_name] = {
                'original': canny_data['original'],
                'edges': edges,
                'our_hough': our_result,
                'cv_hough': cv_result,
                'our_lines': our_lines,
                'cv_lines': lines
            }
        return results

    def _draw_cv_lines(self, image, lines):
        if len(image.shape) == 2:
            result = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        else:
            result = image.copy()
        if lines is not None:
            for i in range(min(10, len(lines))):
                rho, theta = lines[i][0]
                a = np.cos(theta)
                b = np.sin(theta)
                x0 = a * rho
                y0 = b * rho
                x1 = int(x0 + 1000 * (-b))
                y1 = int(y0 + 1000 * (a))
                x2 = int(x0 - 1000 * (-b))
                y2 = int(y0 - 1000 * (a))
                cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 2)
        return result

    def generate_comparison_figures(self, canny_results, hough_results):
        n_images = len(canny_results)
        fig, axes = plt.subplots(n_images, 3, figsize=(15, 5*n_images))
        if n_images == 1:
            axes = axes.reshape(1, -1)
        for i, (img_name, data) in enumerate(canny_results.items()):
            axes[i, 0].imshow(data['original'], cmap='gray')
            axes[i, 0].set_title(f'{img_name.title()} - Original')
            axes[i, 0].axis('off')
            axes[i, 1].imshow(data['our_canny'], cmap='gray')
            axes[i, 1].set_title('Our Canny')
            axes[i, 1].axis('off')
            axes[i, 2].imshow(data['cv_canny'], cmap='gray')
            axes[i, 2].set_title('OpenCV Canny')
            axes[i, 2].axis('off')
        plt.tight_layout()
        plt.savefig('canny_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()

        fig, axes = plt.subplots(n_images, 4, figsize=(20, 5*n_images))
        if n_images == 1:
            axes = axes.reshape(1, -1)
        for i, (img_name, data) in enumerate(hough_results.items()):
            axes[i, 0].imshow(data['original'], cmap='gray')
            axes[i, 0].set_title(f'{img_name.title()} - Original')
            axes[i, 0].axis('off')
            axes[i, 1].imshow(data['edges'], cmap='gray')
            axes[i, 1].set_title('Canny Edges')
            axes[i, 1].axis('off')
            axes[i, 2].imshow(data['our_hough'])
            axes[i, 2].set_title('Our Hough Lines')
            axes[i, 2].axis('off')
            axes[i, 3].imshow(data['cv_hough'])
            axes[i, 3].set_title('OpenCV Hough Lines')
            axes[i, 3].axis('off')
        plt.tight_layout()
        plt.savefig('hough_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()

    def analyze_results(self, canny_results, hough_results):
        print("\n" + "="*50)
        print("QUANTITATIVE ANALYSIS")
        print("="*50)
        for img_name in canny_results.keys():
            print(f"\n{img_name.upper()} IMAGE:")
            print("-" * 30)
            our_edges = canny_results[img_name]['our_canny']
            cv_edges = canny_results[img_name]['cv_canny']
            our_edge_count = np.sum(our_edges > 0)
            cv_edge_count = np.sum(cv_edges > 0)
            print(f"Canny Edge Pixels:")
            print(f"  Our implementation: {our_edge_count}")
            print(f"  OpenCV: {cv_edge_count}")
            print(f"  Ratio: {our_edge_count/cv_edge_count:.2f}" if cv_edge_count > 0 else "  Ratio: N/A")
            our_lines = len(hough_results[img_name]['our_lines'])
            cv_lines = hough_results[img_name]['cv_lines']
            cv_line_count = len(cv_lines) if cv_lines is not None else 0
            print(f"Hough Lines Detected:")
            print(f"  Our implementation: {our_lines}")
            print(f"  OpenCV: {cv_line_count}")
            if our_lines > 0:
                avg_votes = np.mean([line[2] for line in hough_results[img_name]['our_lines'][:5]])
                print(f"  Average votes (our top 5): {avg_votes:.1f}")

def main():
    print("Computer Vision Assignment 2 - Canny Edge Detection & Hough Line Transform")
    print("="*80)
    processor = ImageProcessor()
    print("\n1. Loading and preprocessing images...")
    images = processor.load_and_preprocess_images()
    print("\n2. Comparing Canny edge detection methods...")
    canny_results = processor.compare_canny_methods(images)
    print("\n3. Comparing Hough line transform methods...")
    hough_results = processor.compare_hough_methods(canny_results)
    print("\n4. Generating comparison figures...")
    processor.generate_comparison_figures(canny_results, hough_results)
    print("\n5. Analyzing results...")
    processor.analyze_results(canny_results, hough_results)
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("Check the generated PNG files for visual comparisons.")
    print("="*80)

if __name__ == "__main__":
    main()
