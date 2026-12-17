import io
import torchvision.transforms as T
from PIL import Image

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class JPEGCompress:
    """Re-saves a PIL image as JPEG at a fixed quality factor (qf) in memory."""
    def __init__(self, qf):
        self.qf = qf

    def __call__(self, img):
        buffer = io.BytesIO()
        img.convert("RGB").save(buffer, "JPEG", quality=self.qf)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


def get_rgb_transform(train, debias=True, resize=128, jpeg_qf=96, crop=128):
    steps = []
    if debias:
        steps += [T.Resize(resize), JPEGCompress(jpeg_qf)]
    if train:
        steps += [T.RandomHorizontalFlip(), T.RandomCrop(crop, pad_if_needed=True)]
    else:
        steps += [T.CenterCrop(crop)]
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)