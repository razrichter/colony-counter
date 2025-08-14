# Custom exception for NotanImage errors

class NoColoniesFoundError(Exception):
    """No colonies were found in the image."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"NoColoniesFoundError: {self.message}"
    
class NotanImageError(Exception):
    """File is not a valid image or cannot be processed."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"NotanImageError: {self.message}"


class NoPlateFoundError(Exception):
    """No plate was found in the image."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"NoPlateFoundError: {self.message}"


class NoComputableThresholdError(Exception):
    """No auto-computable threshold was found.
    (i.e. no local minima in the histogram was found past the maximum peak index)
    Generally indicates a lawn or empty plate"""

    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"NoComputableThresholdError: {self.message}"
