"""Import-only compatibility for pinned 2022 Detectron2 and current Pillow."""


def apply():
    from PIL import Image
    # Pillow removed this old spelling of BILINEAR. The affected ExtentTransform
    # default is not used in this experiment's ResizeShortestEdge preprocessing.
    if not hasattr(Image, "LINEAR"):
        Image.LINEAR = Image.Resampling.BILINEAR
