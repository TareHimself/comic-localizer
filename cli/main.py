import argparse
import asyncio
import os
import cv2
from comic_localizer_config import ConfigError, default_registry, load_pipeline


class SmartFormatter(argparse.HelpFormatter):
    def _split_lines(self, text, width):
        if text.startswith("R|"):
            return text[2:].splitlines()
        # this is the RawTextHelpFormatter._split_lines
        return argparse.HelpFormatter._split_lines(self, text, width)


# def list_to_json()


def read_image(source_path):
    return cv2.imread(source_path, cv2.IMREAD_COLOR_RGB)


def write_image(source_path, destination, image):
    dest_name = os.path.basename(source_path)
    cv2.imwrite(
        os.path.join(destination, dest_name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )


async def main():
    parser = argparse.ArgumentParser(
        prog="Comic Localizer",
        description="Translates Comic Pages",
        formatter_class=SmartFormatter,
        exit_on_error=True,
    )

    parser.add_argument(
        "-f",
        "--files",
        nargs="+",
        help="A list of images to convert or path to a folder of images",
        required=True,
    )

    parser.add_argument(
        "-o", "--output", type=str, help="The output directory", default="./out"
    )

    parser.add_argument("-b", "--batch", type=int, default=4, help="The batch size")

    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="The yaml config to use",
        required=True,
    )

    args = parser.parse_args()
    files = args.files
    batch_size: int = args.batch
    output_dir: str = os.path.abspath(args.output)
    files = [
        os.path.abspath(x)
        for x in (
            [os.path.join(files[0], x) for x in os.listdir(files[0])]
            if len(files) == 1 and os.path.isdir(files[0])
            else files
        )
    ]
    config_file_path = os.path.abspath(args.config)

    os.makedirs(output_dir, exist_ok=True)

    try:
        pipeline = load_pipeline(config_file_path, default_registry())
    except ConfigError as error:
        parser.exit(1, f"{error}\n")

    for batch_start in range(0, len(files), batch_size):
        print(f"Processing batch [{batch_start} : {batch_start + batch_size}]")
        target_files = files[batch_start : batch_start + batch_size]
        images = await asyncio.gather(
            *[asyncio.to_thread(read_image, file_path) for file_path in target_files]
        )

        results = await pipeline(images)

        await asyncio.gather(
            *[
                asyncio.to_thread(write_image, file_path, output_dir, result)
                for file_path, result in zip(target_files, results)
            ]
        )
        print("Done")


if __name__ == "__main__":
    asyncio.run(main())
