import base64
import re
import time
from collections import deque
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Tuple, List, Set, Optional, Dict, Deque
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from knowledge.processor.import_processor.base import BaseNode, T, setup_logging
from knowledge.processor.import_processor.exceptions import StateFieldError, FileProcessingError
from knowledge.processor.import_processor.state import ImportGraphState, create_default_state
from knowledge.utils.clients.ai_clients import AIClients
from knowledge.utils.clients.storage_clients import StorageClients


@dataclass # Image context data container.
class ImageContext:
    """
    Text surrounding an image in the source document.
    """
    head: str # Preceding heading.
    pre_text: str # Text before the image.
    post_text: str # Text after the image.

@dataclass
class ImageInfo:
    image_context: ImageContext    # Surrounding document text.
    name: str                  # Image filename.
    path: str                      # Local image path.

class _VLM:
    """
    Generate image summaries from the image and its surrounding text.
    """

    def __init__(self, logger: Logger, request_per_minute: int, max_workers: int = 10):
        self.logger = logger
        self.request_per_minute = request_per_minute
        self.max_workers = max_workers

    def _summary_all(self, md_name: str, img_info_list: List[ImageInfo], vl_model: str) -> Dict[str, str]:
        """
        Generate a summary for each image using the vision-language model.
        Args:
            vl_model: The model name.
            img_info_list: Images and their document context.
            md_name: The Markdown document name.

        Returns:
            Dict[str, str]: {'image_name':'summary'}
        """
        summaries = {}
        request_timestamps: Deque[float] = deque()

        # Get the vision model client.
        try:
            vlm_client = AIClients.get_vlm_client()
        except Exception as e:
            for img_info in img_info_list:
                summaries[img_info.name] = '暂无摘要'
            return summaries

        # Give each worker one image at a time.
        def summarize(img_info: ImageInfo) -> Tuple[str, str]:
            summary = self._summary_one(md_name, img_info, vlm_client, vl_model)
            return img_info.name, summary

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = executor.map(summarize, img_info_list)
            summaries = dict(results)


        # for img_info in img_info_list:
        #     self._enforce_rate_limit(request_timestamps, self.request_per_minute, )
        #     summaries[img_info.name] = self._summary_one(md_name, img_info, vlm_client, vl_model)

        # Log the number of summaries before returning.
        self.logger.info(f'Generated {len(summaries)} image summaries')
        return summaries


    # noinspection PyTypeChecker
    def _summary_one(self, md_name: str, img_info: ImageInfo, vlm_client: OpenAI, vl_model: str) -> str:
        """

        Args:
            md_name: Document name used as context for the model.
            img_info: Image information, including the heading and nearby text.
            vlm_client: The OpenAI-compatible client.
            vl_model: The vision model name.

        Returns:
            str: The image description returned by the model.
        """

        # Build the text context for the vision model.
        parts = [p for p in
                 (img_info.image_context.head, img_info.image_context.pre_text, img_info.image_context.post_text) if p]

        if parts:
            final_context_for_vlm = '\n'.join(parts)
        else:
            final_context_for_vlm = '暂无上下文'

        # Encode the image bytes as a base64 data URL for the API.
        try:
            with open(img_info.path, 'rb') as f:
                img_data = base64.b64encode(f.read()).decode('utf-8')
        except IOError as e:
            return '暂无图片'

        # Request an image summary.
        try:
            completion = vlm_client.chat.completions.create(
                model=vl_model,
                messages=[{
                    'role': 'user',
                    'content': [
                        {
                            'type': 'text',
                            'text': (f"任务：为Markdown文档中的图片生成一个简短的中文标题。\n"
                                    f"背景信息：\n"
                                    f"  1. 所属文档标题：\"{md_name}\"\n"
                                    f"  2. 图片上下文：{final_context_for_vlm}\n"
                                    f"请结合图片内容和上述上下文信息，"
                                    f"用中文简要总结这张图片的内容，"
                                    f"生成一个精准的中文标题摘要（不要包含图片二字），只需要标题，其余一概不要，不要输出除了标题的其他内容。"
                            )
                        },{
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{img_data}"
                            },
                        }
                    ]
                }],
            )
            self.logger.info('Vision model generated an image summary')
            return completion.choices[0].message.content.strip()
        except Exception as e:
            return '暂无摘要'

    # def _enforce_rate_limit(
    #         self, timestamps: Deque[float],
    #         max_requests: int,
    #         window: int = 60,
    # ):
    #     now = time.time()
    #     while timestamps and now - timestamps[0] >= window:
    #         timestamps.popleft()
    #
    #     if len(timestamps) >= max_requests:
    #         sleep_dur = window - (now - timestamps[0])
    #         if sleep_dur > 0:
    #             self.logger.info(
    #                 f"Rate limit reached. Waiting {sleep_dur:.2f} seconds..."
    #             )
    #             time.sleep(sleep_dur)
    #         now = time.time()
    #         while timestamps and now - timestamps[0] >= window:
    #             timestamps.popleft()
    #
    #     timestamps.append(now)




class _MdFileHandler:
    """
    1. Read the Markdown and locate its image directory.
    2. Save a separate copy of the processed Markdown.
    """
    def __init__(self, logger: Logger, node_name: str):
        self.logger = logger
        self.node_name = node_name

    def validate_and_read_md_file(self, state) -> Tuple[str, Path, Path]:
        """
        Validate the path and read the Markdown and image directory.
        Args:
            state: The state returned by the previous workflow node.

        Returns:
            Tuple[str, Path, Path]
        """
        # Read and validate the Markdown path.
        md_path = state.get('md_path', '')
        if not md_path:
            raise StateFieldError(node_name=self.node_name, field_name='md_path')

        # Normalize the Markdown path.
        md_path_obj = Path(md_path)
        if not md_path_obj.exists():
            raise StateFieldError(node_name=self.node_name, field_name='md_path')

        try:
            with open(md_path_obj, 'r', encoding='utf-8') as f:
                md_content = f.read()
        except IOError:
            self.logger.error(f'Could not open Markdown file {md_path_obj.name}')
            raise FileProcessingError(message='Could not open the Markdown file', node_name=self.node_name)

        # Locate the image directory.
        img_dir = md_path_obj.parent / 'images'

        return md_content, md_path_obj, img_dir

    def backup(self, md_path_obj: Path, new_md_content: str) -> str:
        self.logger.info("[step_5] Save the processed file")

        new_file_path = md_path_obj.with_name(
            f"{md_path_obj.stem}_new{md_path_obj.suffix}"
        )
        try:
            with open(new_file_path, "w", encoding="utf-8") as f:
                f.write(new_md_content)
            self.logger.info(f"Saved the processed file to: {new_file_path}")
        except IOError as e:
            self.logger.error(f"Could not write {new_file_path}: {e}")
            raise FileProcessingError(
                f"Could not write the processed file: {e}", node_name="md_img_node"
            )
        return str(new_file_path)



class _ImageScanner:
    """
    1. Find supported files in the image directory.
    2. Locate their references in Markdown.
    3. Read the surrounding text.
    4. Package each image with its context.
    """
    def __init__(self, logger: Logger):
        self.logger = logger

    def scan_img_dir(self, img_path_obj: Path, md_content: str, img_content_length: int, image_extensions: Set[str]) -> List[ImageInfo]:
        """
        1. Scan the image directory.
        2. Locate each image in the Markdown.
        3. Extract its context.
        4. Store the path and context in ImageInfo.

        Args:
            image_extensions: Supported image extensions.
            img_path_obj: The image directory.
            md_content: Markdown source text.
            img_content_length: Context target length on each side of an image.

        Returns:
            List[ImageInfo]
        """

        img_info_list = []
        # Inspect each image directory entry.
        for img_path in img_path_obj.iterdir():
            # Skip subdirectories.
            if not img_path.is_file():
                continue
            # Skip unsupported file types.
            if img_path.suffix not in image_extensions:
                continue
            # Read the text around the image.
            context : Optional[ImageContext | None] = self._find_context(img_path.name, md_content, img_content_length)
            # Skip images without a matching reference.
            if not context:
                continue
            # Store the image and its context.
            img_info_list.append(ImageInfo(
                name=img_path.name,
                path=str(img_path),
                image_context = context
            ))
            self.logger.info(f'Found context for {len(img_info_list)} images')
        return img_info_list

    def _find_context(self, img_name: str, md_content: str, img_content_length: int) -> Optional[ImageContext | None]:
        """
        Find the context surrounding an image reference.
        Args:
            img_name: The image filename.
            md_content: Markdown source text.
            img_content_length: Context target length.

        Returns:
            An ImageContext when the reference exists.
            None when the reference is missing.
        """

        # Locate the image reference in Markdown.
        # Build the pattern for that image.
        pattern = re.compile(r'!\[.*?\]\(.*?' + re.escape(img_name) + r'.*?\)')
        # Split the source into lines.
        md_lines = md_content.split('\n')
        # Find the line with the matching reference.
        for md_index, md_line in enumerate(md_lines):
            if not pattern.match(md_line):
                continue
            # Scan up to the nearest heading and omit other images from the context.
            head, head_before_index = self._find_near_head(md_lines, md_index, pattern = 'forward')
            before_lines = md_lines[head_before_index + 1 : md_index]
            before_context = self._extract_limited_context(before_lines, img_content_length, direction='forward')

            # Scan down to the nearest heading and omit that heading and other images.
            next_head, head_after_index = self._find_near_head(md_lines, md_index, pattern = 'backward')
            after_lines = md_lines[md_index + 1 : head_after_index]
            after_context = self._extract_limited_context(after_lines, img_content_length, direction='backward')

            return ImageContext(
                head = head,
                pre_text=before_context,
                post_text=after_context,
            )
        return None

    def _find_near_head(self, md_lines: list, md_index: int, pattern: str) -> Tuple[str, int] :
        """
        Find the nearest heading in the requested direction.
        Args:
            pattern: The scan direction.
            md_lines: The Markdown source split into lines.
            md_index: The image reference's line index.

        Returns:
            Tuple[str, int]: The heading text and its line index.
        """
        if pattern == 'forward':
            for i in range(md_index -1, -1, -1):
                if re.match(r'#{1,6}\s+' , md_lines[i]):
                    return md_lines[i], i
            return '', -1

        if pattern =='backward':
            for i in range(md_index +1, len(md_lines), 1):
                if re.match(r'#{1,6}\s+' , md_lines[i]):
                    return md_lines[i], i
            return '', len(md_lines)

        return '', -1

    def _extract_limited_context(self, extracted_lines: list, img_content_length: int, direction) -> str:
        """
        Limit context by paragraphs rather than cutting mid-paragraph.
        A blank line or an image reference starts a new paragraph.
        Args:
            extracted_lines:
            img_content_length:
            direction:

        Returns:
            str: The selected context.
        """

        current_paragraph = []
        paragraphs = []

        # Group the extracted lines into paragraphs.
        for line in extracted_lines:
            # Check for a blank line.
            is_blank_line = not line.strip()
            # Check for another image reference.
            is_other_img = re.match(r'!\[.*?\]\(.*?\)$',
                                    line.strip())

            if is_blank_line or is_other_img:
                if current_paragraph:
                    # Save the current paragraph at its boundary.
                    paragraphs.append('\n'.join(current_paragraph))
                    current_paragraph = []
                continue
            # Add the line to the current paragraph.
            current_paragraph.append(line)

        # Save the last paragraph.
        if current_paragraph:
            paragraphs.append('\n'.join(current_paragraph))

        # When scanning up, start with the paragraphs closest to the image.
        if direction == 'forward':
            paragraphs.reverse()

        # Honor the length limit and keep at least one paragraph.
        selected = []
        total = 0
        for paragraph in paragraphs:
            if total + len(paragraph) > img_content_length and selected:
                break
            selected.append(paragraph)
            total = total + len(paragraph)

        # Restore the document order.
        if direction == 'forward':
            selected.reverse()

        return '\n\n'.join(selected)









class _ImageUploader:
    """

    """
    def __init__(self, logger: Logger):
        self.logger = logger


    def upload_and_replace(self, md_content: str, object_folder_name: str, summaries: Dict,
                           img_info_list: List[ImageInfo], minio_url: str, minio_bucket_name: str):
        """
        Upload images to MinIO and update their links and summaries in the Markdown.
        Args:
            minio_bucket_name: The target bucket.
            minio_url (str):
            object_folder_name: The object prefix, derived from the filename.
            md_content:
            summaries: Image descriptions from the vision model.
            img_info_list: The images and their context.
        Returns:
            str: The updated Markdown source.
        """
        remote_urls = {}    # Map image filenames to their MinIO URLs.

        # Upload the images.
        remote_urls = self._upload_all(object_folder_name, img_info_list, minio_bucket_name, minio_url)

        # Replace the local image references.
        md_content = self._update_all(remote_urls, md_content, summaries, img_info_list)
        return md_content



    def _upload_all(self, object_folder_name, img_info_list, minio_bucket_name, minio_url) -> Dict[str, str]:
        """
        Upload all images to MinIO.
        Args:
            object_folder_name:
            img_info_list:

        Returns:
            None:
        """
        remote_urls = {}  # Map image filenames to their MinIO URLs.

        # Get the MinIO client.
        try:
            minio_client = StorageClients.get_minio_client()
        except Exception as e:
            self.logger.info('Could not initialize the MinIO client')
            for img_info in img_info_list:
                remote_urls[img_info.name] = img_info.path
            return remote_urls

        # Upload each image and record its URL.
        for img_info in img_info_list:
            object_name = object_folder_name + '/' + img_info.name
            try:
                minio_client.fput_object(minio_bucket_name, object_name, img_info.path)
                self.logger.info(f'Uploaded {img_info.name} to MinIO')

                # Build the object URL from the configured endpoint, bucket, and object name.
                remote_urls[img_info.name] = minio_url + '/' + minio_bucket_name + '/' +object_name
            except Exception as e:
                # Keep the original path if the upload fails.
                remote_urls[img_info.name] = img_info.path

        for url in remote_urls:
            url = url.replace(" ", "%20")

        self.logger.info(f'Uploaded {len(remote_urls)} images')
        return remote_urls

    def _update_all(self, remote_urls, md_content, summaries, img_info_list) -> str:
        # Match each Markdown image reference and capture its filename.
        pattern = re.compile(r'!\[(.*?)\]\((.*?)\)')
        def replacer(match: re.Match) -> str:
            for img_name, img_summary in summaries.items():
                if img_name == Path(match.group(2)).name:
                    return f'![{img_summary}]({remote_urls[img_name]})'
            return group(0)
        return pattern.sub(replacer, md_content)



class MdToImgNode(BaseNode):
    name = 'md_to_img_node'
    def __init__(self):
        super().__init__()
        config = self.config
        self._md_file_handler = _MdFileHandler(self.logger, self.name)
        self._img_scanner = _ImageScanner(self.logger)
        self._vlm_summarizer = _VLM(self.logger, config.requests_per_minute, 30)
        self._img_uploader = _ImageUploader(self.logger)

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """

        Args:
            state:

        Returns:

        """

        # Read the Markdown and locate its image directory.
        self.log_step('step1', 'Validate and read the Markdown and image directory')
        md_content, md_path_obj, img_path_obj = self._md_file_handler.validate_and_read_md_file(state)
        # Skip image processing if the image directory is missing.
        if not img_path_obj:
            state['md_content'] = md_content
            return state

        # Collect images and their surrounding text.
        img_info_list: List[ImageInfo] = self._img_scanner.scan_img_dir(img_path_obj, md_content,
                                                                        self.config.img_content_length,
                                                                        self.config.image_extensions)

        # Summarize the images with the vision model.
        summaries: Dict[str, str] = self._vlm_summarizer._summary_all(md_path_obj.stem, img_info_list, self.config.vl_model)
        print(summaries)

        # Upload images to MinIO.
        new_md_content = self._img_uploader.upload_and_replace(md_content,
                                                               md_path_obj.parent.stem, summaries, img_info_list,
                                                               self.config.get_minio_base_url(), self.config.minio_bucket)

        # Save the processed Markdown.
        new_file_path = self._md_file_handler.backup(md_path_obj, new_md_content)
        state['md_content'] = new_md_content
        print(state)
        return state


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("markdown_file", help="Markdown file")
    args = parser.parse_args()
    state = create_default_state(md_path = args.markdown_file)
    node = MdToImgNode().process(state)
    setup_logging()
