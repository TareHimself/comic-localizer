from comic_localizer.pipelines.image_to_image import ImageToImagePipeline
from comic_localizer.core.plugin import ColorDetector
from comic_localizer.cleaning.opencv import OpenCvCleaner
from comic_localizer.detection.exported import ExportedDetector
from comic_localizer.segmentation.text_mask import TextMaskSegmenter
from comic_localizer.translation.deepl import DeepLTranslator
from comic_localizer.ocr.manga_ocr import MangaOCR
from comic_localizer.drawing.horizontal import HorizontalDrawer
import asyncio
import cv2
import torch


async def main():
    device = torch.device("cpu")
    pipeline = ImageToImagePipeline(
        translator=DeepLTranslator(auth_key="Some deepl api key"),
        detector=ExportedDetector(r"Some detector.pt2 path", device=device),
        segmenter=TextMaskSegmenter(device=device),
        cleaner=OpenCvCleaner(),  # AllWhiteCleaner(),
        drawer=HorizontalDrawer(font_file=r"Some Font File"),
        ocr=MangaOCR(device=device),  # MangaOcr(device=torch.device('cuda:0')),
        color_detector=ColorDetector(),
    )
    image = cv2.imread(r"./file.png", cv2.IMREAD_COLOR_RGB)
    result = (await pipeline([image]))[0]
    cv2.imwrite("./translated.png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    asyncio.run(main())
