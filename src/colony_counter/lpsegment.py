import math
import numpy as np
import cv2
from scipy.ndimage import maximum_filter

import logging
log = logging.getLogger(__name__)

def min_covering_circles(image: np.ndarray, lowest_maxima: int = 6, max_overlap: int = 0.8, min_size: int = 5, max_size: int = 100) -> tuple[list[tuple[int, int, int]], int, int]:
    """
    Finds the minimum number of circles to describe the image
    <image> is a 2D numpy array representing either 1 colony (circle) or a small number of intersecting colonies (circles).
    Colonies are not necessarily of the same size
    Each colony has to have started as a distinct circular region.
    When one colony contacts another, growth at the boundary is decreased or stops entirely.
    This means that the edges of the predicted circles _never_ overlap with the center of a neighboring circle, 
    and that the radii of the predicted circles do not exceed the edges of the image
    The returned tuple contains:
        - circles: List of (x, y, r) tuples for each circle
        - positive_error: Number of pixels covered outside the white region.
        - negative_error: Number of white region pixels not covered.
    """
    # Ensure image is binary
    if len(image.shape) != 2 or image.dtype != np.uint8:
        raise ValueError("Input image must be a 2D binary numpy array of type uint8.")
    
    # Find contours to identify potential colony regions
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Compute centroid of the contour of the thresholded image
    M = cv2.moments(image)
    if M["m00"] != 0:
        centroid = np.array([int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])])
    else:
        h, w = image.shape
        centroid = np.array([w // 2, h // 2])
    # If no contours found, return empty result
    if not contours:
        return [], 0, 0
    log.info(f"Found {len(contours)} contours.")
    # Find potential circle centers using distance transform
    dist_transform = cv2.distanceTransform(image, cv2.DIST_L2, 3)
    
    # Use local maxima of distance transform as potential circle centers
    local_max = maximum_filter(dist_transform, size=5) == dist_transform
    local_max[dist_transform <= lowest_maxima] = 0  # Filter out small maxima
    # Get coordinates of potential centers
    centers = np.column_stack(np.nonzero(local_max))
    
    # If no centers found, try a different approach with contours
    if len(centers) == 0:
        log.info("No local maxima found, using contours to find circles.")
        circles = []
        for contour in contours:
            (x, y), radius = cv2.minEnclosingCircle(contour)
            circles.append((int(x), int(y), int(radius)))
        
        # Calculate errors
        circle_mask = np.zeros_like(image)
        for x, y, r in circles:
            cv2.circle(circle_mask, (x, y), r, 1, -1)
        
        positive_error = np.sum((circle_mask == 1) & (image == 0))
        negative_error = np.sum((circle_mask == 0) & (image == 1))
        
        return circles, positive_error, negative_error
    
    # For each center, find optimal radius
    circles = []
    log.info(f'Found {len(centers)} potential centers.')
    for y, x in centers:
        # Crop a region around the center
        max_radius = int(dist_transform[y, x]) + 5
        radius = int(dist_transform[y, x])
        circles.append((int(x), int(y), radius))
    log.debug(f'{circles}')
    # Prune circles based on size
    circles = [c for c in circles if min_size <= c[2] <= max_size]
    if not circles:
        log.warning("No valid circles found after pruning by size.")
        return [], 0, 0
    # Merge circles that are too close and likely represent the same colony
    final_circles = []
    for i, (x1, y1, r1) in enumerate(circles):
        keep = True
        for j, (x2, y2, r2) in enumerate(final_circles):
            dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            overlap_area = 0
            if dist < (r1 + r2):
                # Calculate overlap area between two circles
                d = dist
                if d == 0:
                    overlap_area = math.pi * min(r1, r2)**2
                else:
                    r_sq = r1**2
                    R_sq = r2**2
                    part1 = r_sq * math.acos((d**2 + r_sq - R_sq) / (2 * d * r1))
                    part2 = R_sq * math.acos((d**2 + R_sq - r_sq) / (2 * d * r2))
                    part3 = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
                    overlap_area = part1 + part2 - part3
                min_area = math.pi * min(r1, r2)**2
                if overlap_area / min_area > max_overlap:
                    
                    dist1 = np.linalg.norm(np.array([x1, y1]) - centroid)
                    dist2 = np.linalg.norm(np.array([x2, y2]) - centroid)
                    if dist1 < dist2:
                        keep = False
                        break
                    else:
                        final_circles[j] = (x1, y1, r1)
                        keep = False
                        break
        if keep:
            final_circles.append((x1, y1, r1))
    
    # Calculate error metrics
    circle_mask = np.zeros_like(image)
    for x, y, r in final_circles:
        cv2.circle(circle_mask, (x, y), r, 1, -1)
    
    positive_error = np.sum((circle_mask == 1) & (image == 0))
    negative_error = np.sum((circle_mask == 0) & (image == 1))
    
    return final_circles, positive_error, negative_error
    
