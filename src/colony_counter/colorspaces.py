from enum import StrEnum


# OpenCV color spaces: https://opencv.org/blog/color-spaces-in-opencv/
# these are the most likely to be used in this project
#  ('gray', 'bgr', 'bgra', 'rgb', 'rgba', 'hsv', 'lab')
class ColorSpace(StrEnum):
    gray = 'gray'
    bgr = 'bgr'
    bgra = 'bgra'
    rgb = 'rgb'
    rgba = 'rgba'
    hsv = 'hsv'
    lab = 'lab'
    yuv = 'yuv'
