import logging
import math
import numpy as np
import cv2
from pathlib import Path
from typing import Self

from . import exceptions as ex
from .image import Image
from .colorspaces import ColorSpace
from .lpsegment import min_covering_circles

log = logging.getLogger(__name__)


class ColonyCounter:
    """
    Class to count colonies in an image.
    """

    @classmethod
    def read(cls, pathname: str | Path) -> Self:
        image: Image = Image.read_image(pathname)
        return cls(image)

    def __init__(self, image: Image, colorspace: ColorSpace | None = None, label: str = ''):
        self.original_image: Image = image
        self.working_image: Image = image.cvtColor(ColorSpace.gray)
        self.plate_mask: Image | None = None
        self.thresholded_image: Image | None = None
        self.effective_bin_size: int | None = None
        self.computed_threshold: int | None = None
        self.segment_coords = []  # List of (x, y, width, height) tuples for segments
        self.segmented_image: Image | None = None
        self.colony_circles: list[tuple[int, int, int]] = []

    def pipeline(self, **options) -> Self:
        """
        Count colonies in the image using various methods.
        """
        self.mask_plate()
        self.threshold_colonies()
        # self.detect_colonies_by_connected_components()
        self.segment_by_watershed()
        self.count_segments()
        log.info(f'Counting colonies in {self.original_image.label} with options: {options}')
        return self

    # TODO - function to remove empty plate image as background

    def create_plate_mask(self, size_factor):
        img = self.working_image
        thresh = img.threshold(0, 255, otsu=True)  # plate vs background
        circles = thresh.detect_circles_by_hough(min_area=0.5, max_area=0.87, min_dist=img.image.shape[0]//4)
        if not circles:
            raise ex.NoPlateFoundError(
                'No plate detected in the image. Please check the image quality or parameters.'
            )
        # Assume the largest circle is the plate
        largest_circle = max(circles, key=lambda c: c[2])  # largest radius
        adjusted_radius = int(largest_circle[2] * size_factor)
        largest_circle = (largest_circle[0], largest_circle[1], adjusted_radius)
        mask = np.zeros(thresh.image.shape[:2], dtype=np.uint8)
        mask = cv2.circle(mask, (largest_circle[0], largest_circle[1]), largest_circle[2], 255, thickness=-1)
        self.plate_mask = Image(mask, colorspace=ColorSpace.gray)
        return self, mask

    def mask_plate(self, size_factor: float = 0.87) -> Self:
        """
        Mask the plate area in the image.
        """
        _, mask = self.create_plate_mask(size_factor)
        self.working_image = self.working_image.mask(mask)
        return self

    def threshold_colonies(self) -> Self:
        """Threshold the image to isolate colonies."""
        img = self.working_image
        bin_size = 4
        threshold = 1
        for s in range(bin_size, 0, -1):
            if img.colorspace != ColorSpace.gray:
                img = img.cvtColor(ColorSpace.gray)
            histg = img.histogram(bin_size=s)
            hist = histg.histograms[0]  # grayscale only has one channel
            minima, maxima = histg.minima_maxima()[0]  # grayscale only has one channel
            if not len(minima):
                continue
            maxima_y = [int(hist[x][0]) for x in maxima]
            max_peak_idx = maxima[maxima_y.index(max(maxima_y))]
            if max_peak_idx >= max(minima):
                raise ex.NoComputableThresholdError('No computable threshold found. Lawn or empty plate.')
            threshold = (
                next((x for x in minima if x > max_peak_idx)) * histg.bin_size
            )  # we just want the first
            break
        self.effective_bin_size = bin_size
        self.computed_threshold = threshold
        log.info(
            f'Effective bin size: {bin_size}, max peak index: {max_peak_idx * bin_size}, threshold: {threshold}'
        )
        self.thresholded_image = img.threshold(thresh=threshold, thresh_type=cv2.THRESH_BINARY)
        self.working_image = self.thresholded_image
        return self

    # Segmentation methods

    def segment_by_connected_components(self, min_diam: int = 10) -> Self:
        """
        Segment colonies using connected components.
        """
        if self.thresholded_image is None:
            self.threshold_colonies()
        # open and blur to clear out small marks
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opening = cv2.morphologyEx(self.thresholded_image.image, cv2.MORPH_OPEN, kernel, iterations=2)
        opening = cv2.GaussianBlur(opening, (0, 0), sigmaX=3)
        # segment and save coords
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opening)
        segment_coords = []
        for seg in range(1, labels.max()+1):
            img_c = np.uint8(255 * (labels == seg))
            coords = cv2.findNonZero(img_c)  # Find all non-zero points
            x, y, w, h = cv2.boundingRect(coords)  # Find minimum spanning bounding box
            if w < min_diam or h < min_diam:
                continue
            segment_coords.append((x, y, w, h))
        if not segment_coords:
            raise ex.NoColoniesFoundError('No colonies found in the image.')
        self.segment_coords = segment_coords
        self.segmented_image = Image(labels, colorspace=ColorSpace.gray)
        return self

    def colonies_from_segments(self) -> Self:
        """
        Refine segments by removing small areas and merging overlapping segments.
        """
        if not self.segment_coords:
            raise ex.NoColoniesFoundError('No segments to refine.')
        
        colonies = []
        for n, s in enumerate(self.segment_coords):
            log.info(f'Segment {n}: {s}')
            sub_img = self.original_image.crop(*s, border=5).gaussian_blur().threshold(0, otsu=True)
            circles, pos_err, neg_err = min_covering_circles(sub_img.image, max_overlap=0.8)
            # update coordinates to match original image
            circles = [(x + s[0], y + s[1], r) for (x, y, r) in circles]
            colonies.extend(circles)
        self.colony_circles = colonies
        if not colonies:
            raise ex.NoColoniesFoundError('No colonies found in the segments.')
        log.info(f'Found {len(colonies)} colonies from segments.')
        return self