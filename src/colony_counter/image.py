import cv2
import numpy as np
import matplotlib as mpl
from pathlib import Path
from typing import Self
import logging
from .exceptions import NotanImageError
from .colorspaces import ColorSpace
import matplotlib.pyplot as plt

log = logging.getLogger(__name__)


class Histogram:
    """Wrapper for OpenCV histograms.
    Provides methods to calculate and visualize histograms of images.
    >>> from colony_counter.image import Image, Histogram, ColorSpace
    >>> img = Image.read('path/to/image.jpg')
    >>> hist = Histogram.from_image(img, bin_size=4)
    >>> hist.show()  # doctest: +SKIP
    """

    def __init__(self, hists, colorspace=ColorSpace.gray, bin_size=1):
        self.histograms = hists
        self.colorspace = colorspace
        self.bin_size = bin_size
        self.minima = []
        self.maxima = []
        self.marks = []

    @classmethod
    def from_image(cls, image, bin_size=1):
        bins = 256 // bin_size
        planes = cv2.split(image.image)

        hists = tuple(cv2.calcHist([p], [0], None, [bins], [0, 256]) for p in planes)
        return cls(hists, image.colorspace, bin_size=bin_size)

    @property
    def x_values(self):
        """Return the (bin_size-aware) x values for the histogram."""
        return [n * self.bin_size for n in range(len(self.histograms[0]))]

    def smooth(self, sigma=3):
        """Smooth the histograms using a Gaussian filter."""
        smoothed = [
            cv2.GaussianBlur(hist, (sigma, sigma), 0, borderType=cv2.BORDER_REPLICATE)
            for hist in self.histograms
        ]
        return Histogram(smoothed, self.colorspace, bin_size=self.bin_size)

    def minima_maxima(self) -> list[tuple[tuple[int], tuple[int]]]:
        """
        Find local minima and maxima in the histograms.
        Returns a tuple of (minima, maxima) for each histogram.
        """
        minima_maxima = []
        for hist in self.histograms:
            hist = hist.flatten()
            diffs = np.diff(hist)
            local_maxima = np.where((diffs > 0) & (np.roll(diffs, -1) < 0))[0] + 1
            local_maxima = [int(x) for x in local_maxima]
            local_minima = np.where((diffs < 0) & (np.roll(diffs, -1) > 0))[0] + 1
            local_minima = [int(x) for x in local_minima]
            self.minima.append(local_minima)
            self.maxima.append(local_maxima)
            minima_maxima.append((local_minima, local_maxima))
        return minima_maxima

    def show(self, ax=None, semilog=False):
        if ax is None:
            ax = plt.gca()
        match self.colorspace:
            case ColorSpace.gray:
                colors = ['black']
            case ColorSpace.bgr:
                colors = ['blue', 'green', 'red']
            case ColorSpace.rgb:
                colors = ['red', 'green', 'blue']
            case ColorSpace.hsv:
                colors = ['green', 'gray', 'black']
            case ColorSpace.lab:
                colors = ['black', 'red', 'green']
            case ColorSpace.bgra:
                colors = ['blue', 'green', 'red', 'gray']
            case ColorSpace.rgba:
                colors = ['red', 'green', 'blue', 'gray']
        for i, hist in enumerate(self.histograms):
            hist = hist.flatten()
            hist_x = self.x_values
            if semilog:
                ax.semilogy(hist_x, hist, color=colors[i])
            else:
                ax.plot(hist_x, hist, color=colors[i])
            # TODO: fix the colors of minima/maxima in multi-channel histograms
            if self.minima:
                minima = self.minima[i]
                minima_x = [self.x_values[x] for x in minima]
                minima_ymin = (0,) * len(minima)
                minima_ymax = [int(hist[x]) for x in minima]
                minima_colors = ('blue',) * len(minima)
                ax.vlines(minima_x, minima_ymin, minima_ymax, colors=minima_colors, linewidth=1)
            if self.maxima:
                maxima = self.maxima[i]
                maxima_x = [self.x_values[x] for x in maxima]
                maxima_ymin = (0,) * len(maxima)
                maxima_ymax = [int(hist[x]) for x in maxima]
                maxima_colors = ('red',) * len(maxima)
                ax.vlines(maxima_x, maxima_ymin, maxima_ymax, colors=maxima_colors, linewidth=1)

        if self.marks:
            for mark in self.marks:
                ax.axvline(mark, color='orange', linestyle='--', linewidth=1)

        ax.set_xticks(range(0, 256, 32))
        return ax


class Image:
    """
    Wraps OpenCV methods useful for colony counting.
    """

    @classmethod
    def read_image(cls, pathname: str | Path) -> Self:
        if isinstance(pathname, str):
            pathname = Path(pathname)
        if not pathname.exists():
            raise FileNotFoundError(f'File {pathname} does not exist')
        img = cv2.imread(pathname)
        if img is None:
            raise NotanImageError(f'Could not read image from {pathname}')
        dim = len(img.shape)
        if dim == 1:
            colorspace = ColorSpace.gray
        elif dim == 3:
            colorspace = ColorSpace.bgr
        elif dim == 4:
            colorspace = ColorSpace.bgra
        else:
            colorspace = None
        label = f'{pathname}'
        return cls(img, colorspace=colorspace, label=label)

    def __init__(self, img: np.ndarray, colorspace: ColorSpace | None = None, label: str = ''):
        self.image: np.ndarray = img
        self.colorspace: ColorSpace | None = colorspace
        self.label: str = label

    @property
    def dtype(self) -> np.dtype:
        return self.image.dtype

    def copy(self) -> Self:
        """Return a copy of the image."""
        return self.__class__(self.image.copy(), self.colorspace, label=self.label)
    
    def imshow(
        self, label: bool = True, cmap: str | mpl.colors.Colormap = 'gray', ax: mpl.axes.Axes | None = None
    ) -> mpl.axes.Axes:
        if not ax:
            ax = plt.gca()
        match self.colorspace:
            case ColorSpace.gray | ColorSpace.rgb | ColorSpace.rgba | None:
                img = self
            case ColorSpace.bgr | ColorSpace.hsv | ColorSpace.yuv | ColorSpace.lab:
                img = self.cvtColor(ColorSpace.rgb)
        ax.imshow(img.image, cmap=cmap, aspect='equal')

        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(labelbottom=False, labelleft=False)
        if label:
            ax.set_title(self.label, loc='left', y=1.0, fontsize='xx-small')
        return ax
    
    def save(self, pathname: str | Path) -> None:
        """Save the image to a file."""
        if isinstance(pathname, str):
            pathname = Path(pathname)
        if not pathname.suffix:
            pathname = pathname.with_suffix('.jpg')
        cv2.imwrite(str(pathname), self.image)
        log.info(f'Saved image to {pathname}')

    def cvtColor(self, to: ColorSpace = ColorSpace.gray) -> Self:
        cvt_mode = None
        # ('gray', 'bgr', 'rgb', 'hsv', 'lab')
        img = self.image

        # convert to uint8 if necessary -- necessarily kills range of values
        if np.issubdtype(img.dtype, np.floating):
            img = (img*255.0).astype(np.uint8)
        elif (np.issubdtype(img.dtype, np.integer) and img.dtype.itemsize > 1):
            img = img.astype(np.uint8)

        match (self.colorspace, to):
            # BGR2 ...
            case (ColorSpace.bgr, ColorSpace.gray):
                cvt_mode = cv2.COLOR_BGR2GRAY
            case (ColorSpace.bgr, ColorSpace.rgb):
                cvt_mode = cv2.COLOR_BGR2RGB
            case (ColorSpace.bgr, ColorSpace.hsv):
                cvt_mode = cv2.COLOR_BGR2HSV
            case (ColorSpace.bgr, ColorSpace.lab):
                cvt_mode = cv2.COLOR_BGR2LAB
            # RBG2 ...
            case (ColorSpace.rgb, ColorSpace.bgr):
                cvt_mode = cv2.COLOR_RGB2BGR
        img = cv2.cvtColor(img, cvt_mode)
        return self.__class__(img, to, label=f'{self.label}:{to}')

    def histogram(self, bin_size: int = 1) -> Histogram:
        hist = Histogram.from_image(self, bin_size=bin_size)
        return hist

    # Image manipulation methods
    def resize(self, max_side: int = 1500) -> Self:
        h, w = self.image.shape[:2]
        scale = max_side / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = self.image
        if scale < 1:
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        elif scale > 1:
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return Image(img, self.colorspace, label=f'{self.label}:resize(max_side={max_side})')

    def crop(self, x: int = 0, y: int = 0, w: int | None = None, h: int | None = None, border: int = 0) -> Self:
        """Crop the image to the specified rectangle."""
        if w is None:
            w = self.image.shape[1] - x
        if h is None:
            h = self.image.shape[0] - y
        img = self.image[y - border:y + h + border, x - border:x + w + border]
        return Image(img, self.colorspace, label=f'{self.label}:crop(x={x}, y={y}, w={w}, h={h}, border={border})')

    def contrast(self, gamma: float = 1.0, contrast: float = 1.0, brightness: float = 1.0) -> Self:
        # contrast/brightness corrections
        # NB, will require blurring after correction
        img = self.image
        if gamma != 1.0:
            invGamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype('uint8')
            # apply gamma correction using the lookup table
            img = cv2.LUT(img, table)
        if contrast != 1 or brightness != 1:
            img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)
        return Image(
            img,
            self.colorspace,
            label=f'{self.label}:correct_color(gamma={gamma}, contrast={contrast}, brightness={brightness})',
        )

    def draw_circle(self, x: int, y: int, radius: int, color: tuple[int, int, int] = (0, 0, 255), thickness: int = 2) -> Self:
        """Draw a circle on the image."""
        img = self.image.copy()
        cv2.circle(img, (x, y), radius, color, thickness)
        return Image(img, self.colorspace, label=f'{self.label}')
    
    def draw_rectangle(self, x: int, y: int, w: int, h: int, color: tuple[int, int, int] = (0, 0, 255), thickness: int = 2) -> Self:
        """Draw a rectangle on the image."""
        img = self.image.copy()
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        return Image(img, self.colorspace, label=f'{self.label})')

    def draw_rectangle_from_circle(self, x: int, y: int, radius: int, color: tuple[int, int, int] = (0, 0, 255), thickness: int = 2) -> Self:
        """Draw a rectangle from a circle on the image."""
        img = self.image.copy()
        cv2.rectangle(img, (x - radius, y - radius), (x + radius, y + radius), color, thickness)
        return Image(img, self.colorspace, label=f'{self.label})')

    def clahe(self, clip_limit: float = 3.0, gridsize: tuple[int, int] = (8, 8)) -> Self:
        if self.colorspace != ColorSpace.gray:
            img = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            cs = ColorSpace.gray
        else:
            img = self.image
            cs = self.colorspace

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=gridsize)
        norm = clahe.apply(img)
        return Image(norm, cs, label=f'{self.label}:clahe(clip_limit={clip_limit}, gridsize={gridsize})')

    ## Blurring
    def gaussian_blur(self, sigma: int = 3) -> Self:
        """Apply Gaussian blur to the image."""
        img = cv2.GaussianBlur(self.image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        return Image(img, self.colorspace, label=f'{self.label}:gaussian_blur(sigma={sigma})')

    def median_blur(self, ksize: int = 3) -> Self:
        """Apply median blur to the image."""
        img = cv2.medianBlur(self.image, ksize)
        return Image(img, self.colorspace, label=f'{self.label}:median_blur(ksize={ksize})')

    def threshold(
        self, thresh: int, maxval: int = 255, otsu: bool = False, thresh_type: int = cv2.THRESH_BINARY
    ):
        """Apply a binary threshold to the image."""
        if thresh < 0 or thresh > 255:
            raise ValueError(f'thresh must be in range [0, 255], got {thresh}')
        if maxval < 0 or maxval > 255:
            raise ValueError(f'maxval must be in range [0, 255], got {maxval}')
        if self.colorspace != ColorSpace.gray:
            img = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        else:
            img = self.image
        if otsu:
            thresh_type |= cv2.THRESH_OTSU
            thresh = 0
        _otsu_thresh, thresh_img = cv2.threshold(img, thresh, maxval, thresh_type)
        if otsu:
            thresh = _otsu_thresh
        return Image(
            thresh_img,
            ColorSpace.gray,
            label=f'{self.label}:threshold(thresh={thresh}, maxval={maxval}, type={thresh_type})',
        )

    def morph(self, morph_type=cv2.MORPH_OPEN, kernel_type=cv2.MORPH_ELLIPSE, kernel_size: int = 5) -> Self:
        """Apply morphological operations to the image."""
        img = self.image.copy()
        kernel = cv2.getStructuringElement(kernel_type, (kernel_size, kernel_size))
        img = cv2.morphologyEx(img, morph_type, kernel)
        return Image(img, self.colorspace, label=f'{self.label}:morph(morph_type={morph_type}, kernel_size={kernel_size})')

    def mask(self, mask: Self | np.ndarray, invert: bool = False):
        """Apply a mask to the image."""
        if isinstance(mask, Image):
            mask = mask.image
        if invert:
            mask = cv2.bitwise_not(mask)
        channels = cv2.split(self.image)
        masked_channels = []
        for channel in channels:
            masked_channels.append(cv2.bitwise_and(channel, channel, mask=mask))
        masked_img = cv2.merge(masked_channels)
        return Image(masked_img, self.colorspace, label=f'{self.label}:mask({"i" if invert else ""})')

    # Image calculations
    def detect_circles_by_contour(
        self,
        min_area: int | float = 10,
        max_area: int | float | None = None,
        min_dist: int | float = 0,
    ) -> list[tuple[int, int, int]]:
        if min_area < 1:
            min_area = self.image.shape[0] * self.image.shape[1] * min_area
        if max_area is None:
            max_area = 0.80  # a circle that basically fills the image
        if max_area < 1:
            max_area = self.image.shape[0] * self.image.shape[1] * max_area
        if self.colorspace != ColorSpace.gray:
            img = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        else:
            img = self.image
        img = cv2.medianBlur(img, 11)  # super blurry
        img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        # Find contours and filter using contour area and aspect ratio
        cnts = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = cnts[0] if len(cnts) == 2 else cnts[1]
        circles = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            (x, y), radius = cv2.minEnclosingCircle(c)
            circles.append((int(x), int(y), int(radius)))
        # Filter circles by minimum distance between centers
        filtered = []
        for circ in sorted(circles, key=lambda x: x[2], reverse=True):
            if all(np.hypot(circ[0] - fc[0], circ[1] - fc[1]) >= min_dist for fc in filtered):
                filtered.append(circ)
        return filtered

    def detect_circles_by_hough(
        self,
        min_area: int | float = 0.1,
        max_area: int | float | None = None,
        dp: float = 1.2,
        min_dist: int = 20,
        param1: int = 100,
        param2: int = 30,
    ) -> list[tuple[int, int, int]]:
        """Detect circles in the image using Hough Transform."""
        if self.colorspace != ColorSpace.gray:
            img = self.cvtColor(ColorSpace.gray).image
        else:
            img = self.image
        img = cv2.medianBlur(img, 5)
        if min_area < 1:
            min_radius = int(np.sqrt(self.size * min_area / np.pi))
        else:
            min_radius = int(np.sqrt(min_area / np.pi))
        if max_area is None:
            max_radius = int(np.sqrt(self.size / np.pi))
        elif max_area <= 1.0:
            max_radius = int(np.sqrt(self.size * max_area / np.pi))
        else:
            max_radius = int(np.sqrt(max_area / np.pi))
            min_area = self.size * min_area
        if max_radius < min_radius:
            max_radius, min_radius = min_radius, max_radius  # swap if radii are inverted
        log.debug(f"Hough: min_radius={min_radius}, max_radius={max_radius}, {dp=}, {min_dist=}, {param1=}, {param2=}")
        circles = cv2.HoughCircles(
            img,
            cv2.HOUGH_GRADIENT,
            dp=dp,
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius,
        )
        if circles is not None:
            circles = np.uint16(np.around(circles))
            return [(c[0], c[1], c[2]) for c in circles[0, :]]
        return []

    def blob_detector(
        self,
        min_threshold: int = 10,
        max_threshold: int = 200,
        threshold_step: int | None = None,
        min_dist_between_blobs: float | None = None,
        blob_color: int | None = None,
        min_area: float | int = 10,
        max_area: float | int | None = None,
        min_circularity: float | None = 0.1,
        max_circularity: float | None = None,
        min_convexity: float | None = 0.87,
        max_convexity: float | None = None,
        min_inertia_ratio: float | None = 0.01,
        max_inertia_ratio: float | None = None,
        min_repeatability: int | None = None,
    ) -> list:
        # Setup SimpleBlobDetector parameters
        params = cv2.SimpleBlobDetector_Params()

        # Thresholds for binarization
        if min_threshold is not None:
            params.minThreshold = min_threshold
        if max_threshold is not None:
            params.maxThreshold = max_threshold
        if threshold_step is not None:
            params.thresholdStep = threshold_step

        if min_dist_between_blobs is not None:
            params.minDistBetweenBlobs = min_dist_between_blobs

        if blob_color is not None:
            params.filterByColor = True
            params.blobColor = blob_color

        # Filter by Area
        if min_area is not None:
            params.filterByArea = True
            if min_area < 1:
                # If min_area is a fraction, convert to absolute area
                min_area = self.image.shape[0] * self.image.shape[1] * min_area
            params.minArea = min_area
        if max_area is not None:
            params.filterByArea = True
            if max_area < 1:
                # If max_area is a fraction, convert to absolute area
                max_area = self.image.shape[0] * self.image.shape[1] * max_area
            params.maxArea = max_area

        # Filter by Circularity
        if min_circularity is not None:
            params.filterByCircularity = True
            params.minCircularity = min_circularity
        if max_circularity is not None:
            params.filterByCircularity = True
            params.maxCircularity = max_circularity

        # Filter by Convexity
        if min_convexity is not None:
            params.filterByConvexity = True
            params.minConvexity = min_convexity
        if max_convexity is not None:
            params.filterByConvexity = True
            params.max_convexity = max_convexity

        # Filter by Inertia
        if min_inertia_ratio is not None:
            params.filterByInertia = True
            params.minInertiaRatio = min_inertia_ratio
        if max_inertia_ratio is not None:
            params.filterByInertia = True
            params.maxInertiaRatio = max_inertia_ratio

        if min_repeatability is not None:
            params.minRepeatability = min_repeatability

        # Create a detector with the parameters
        detector = cv2.SimpleBlobDetector_create(params)

        # Detect blobs
        keypoints = detector.detect(self.image)
        return keypoints

    def connected_components_with_stats(
        self, min_area: float | int | None = None, max_area: float | int | None = None
    ) -> dict:
        """
        Find connected components in the image and return their stats.
        """
        if self.colorspace != ColorSpace.gray:
            img = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        else:
            img = self.image

        # Threshold the image to binary
        _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)

        # Filter by area
        if min_area is not None:
            if min_area <= 1.0:
                min_area = self.image.size * min_area
        else:
            min_area = 0

        if max_area is not None:
            if max_area < 1.0:
                max_area = self.image.size * max_area
        else:
            max_area = self.image.size
        
        res = {
            'num_labels': 0,
            'labels': labels,
            'stats': [],
            'centroids': []
        }
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area or area > max_area:
                res['labels'][labels == i] = 0
                continue
            res['stats'].append(stats[i])
            res['centroids'].append(centroids[i])
            res['num_labels'] += 1
        # Return the stats and centroids of the connected components
        return res

    def segment_watershed(self, thresh=None) -> Self:
        if self.colorspace != ColorSpace.gray:
            img = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        else:
            img = self.image
        if not thresh:
            _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif isinstance(thresh, Image):
            thresh = thresh.image
        # Morphological operations to prepare for watershed
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        # Finding sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        log.info(f'sure_bg: {sure_bg.dtype} sure_fg: {sure_fg.dtype}')
        # Finding unknown region
        unknown = cv2.subtract(sure_bg, sure_fg)
        # Marker labelling
        ret, markers = cv2.connectedComponents(sure_fg)
        # Add one to all labels so that sure background is not 0, but 1
        markers = markers + 1
        # Now, mark the region of unknown with zero
        markers[unknown == 255] = 0
        log.warning(Image(markers, ColorSpace.gray).imshow(label=False, cmap='Set3'))
        log.warning(type(markers))
        # Apply watershed
        if self.colorspace == ColorSpace.gray:
            color_image = cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)
        else:
            color_image = self.image
        log.info(
            f'image: {color_image.shape}, {color_image.dtype} --  markers: {markers.shape}, {markers.dtype}'
        )
        shed = cv2.watershed(color_image, markers)
        return self.__class__(
            shed, colorspace=ColorSpace.gray, label=f'{self.label}:watershed_segmentation()'
        )

    