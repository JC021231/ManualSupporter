import time
from typing import Tuple
from pathlib import Path
import requests
import os
import zipfile
from urllib.parse import urlparse

from dotenv import load_dotenv

from knowledge.processor.import_processor.base import BaseNode, T
from knowledge.processor.import_processor.exceptions import StateFieldError, PdfConversionError
from knowledge.processor.import_processor.state import ImportGraphState, get_default_state


class PdfToMdNode(BaseNode):

    name = 'pdf_to_md_node'
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """

        :param state: The workflow state.
        :return:
        """
        # Resolve the source and destination paths.
        import_file_path_obj, file_dir_obj = self._validate_state(state)
        state['md_path'] = self._excute_mineru(import_file_path_obj, file_dir_obj)
        return state




    def _validate_state(self, state: ImportGraphState) -> Tuple[Path, Path]:
        """
        Validate the input and output paths.
        :param state: The workflow state.
        :return: The PDF path and the output directory.
        """
        self.log_step('step1', 'Validate the input file and output directory')

        import_file_path = state.get('import_file_path', '')
        if not import_file_path:
            raise StateFieldError(node_name=self.name, field_name='import_file_path', expected_type=str)

        # Normalize the input file path.
        import_file_path_obj = Path(import_file_path)

        if not import_file_path_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='import_file_path', expected_type=str, message='The input file does not exist')

        # Get the output directory from state.
        file_dir = state.get('file_dir', '')
        if not file_dir:
            file_dir = import_file_path_obj.parent
        # Normalize the output directory.
        file_dir_obj = Path(file_dir)
        # Check that the directory exists.
        if not file_dir_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='file_dir', expected_type=str, message='The output directory does not exist')

        self.logger.info(f"PDF input: {import_file_path}")
        self.logger.info(f"Output directory: {file_dir}")
        return import_file_path_obj, file_dir_obj

    def _excute_mineru(self, import_file_path_obj: Path, file_dir_obj: Path) -> str:
        """

        :param import_file_path: Path to the source PDF.
        :param file_dir: Path to the output directory.
        :return: Path to the generated Markdown file.
        """
        token = os.getenv('MINERU_TOKEN')
        url = "https://mineru.net/api/v4/file-urls/batch"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        data = {
            "files": [
                {"name": str(import_file_path_obj.name), "data_id": "abcd"}
            ],
            "model_version": "vlm"
        }
        file_path = [import_file_path_obj.as_posix()]
        self.log_step('step1', 'Upload the PDF to MinerU for conversion')
        batch_id = ''
        try:
            response = requests.post(url, headers=header, json=data)
            if response.status_code == 200:
                result = response.json()
                if result["code"] == 0:
                    batch_id = result["data"]["batch_id"]
                    urls = result["data"]["file_urls"]
                    self.logger.info('Created MinerU batch %s', batch_id)
                    for i in range(0, len(urls)):
                        with open(file_path[i], 'rb') as f:
                            res_upload = requests.put(urls[i], data=f)
                            if res_upload.status_code == 200:
                                self.logger.info('Uploaded PDF to MinerU')
                            else:
                                self.logger.warning('MinerU upload failed')
                else:
                    raise PdfConversionError(node_name=self.name, message='PDF upload failed')
            else:
                raise PdfConversionError(node_name=self.name, message='PDF upload failed')
        except Exception as err:
            self.logger.warning('MinerU upload request failed (%s)', type(err).__name__)

        # Poll MinerU for conversion progress.
        url = f"https://mineru.net/api/v4/extract-results/batch/{batch_id}"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        temp_count = 0
        full_zip_url = ''
        while True:
            res = requests.get(url, headers=header)
            if res.json()['data']['extract_result'][0]['state'] == 'done':
                full_zip_url = res.json()['data']['extract_result'][0]['full_zip_url']
                break
            if res.json()['data']['extract_result'][0]['state'] == 'failed':
                raise PdfConversionError(node_name=self.name, message=res.json()['data']['extract_result'][0]['err_msg'])
            time.sleep(15)
            if temp_count >= 20:
                raise PdfConversionError(node_name=self.name, message=f'PDF conversion timed out for batch {batch_id}')

        # Create a directory named for the source file.
        file_dir_obj = file_dir_obj.joinpath(import_file_path_obj.stem)
        try:
            os.mkdir(file_dir_obj)
        except:
            pass

        # Download the conversion results.
        with requests.get(full_zip_url, stream=True, timeout=60) as resp:
            with open(file_dir_obj.joinpath(import_file_path_obj.name), "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        self.log_step('step3',f"Downloaded the conversion archive to {file_dir_obj}")

        # Extract the downloaded archive.
        with zipfile.ZipFile(file_dir_obj.joinpath(import_file_path_obj.name)) as zf:
            zf.extractall(file_dir_obj)
        self.log_step('step4', f'Extracted the archive to {file_dir_obj}')

        # Remove unwanted conversion artifacts.
        for item in file_dir_obj.glob('*'):
            if item.is_file() and item.suffix.lower() != '.md':
                os.remove(item)

        # Return the path to the Markdown file.
        md_path = file_dir_obj.joinpath('full.md')
        print(md_path)
        return str(md_path)





if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("pdf_file", help="PDF file")
    parser.add_argument("output_dir", help="Existing directory for the conversion output")
    args = parser.parse_args()
    load_dotenv(override=True)
    state = get_default_state()
    state['import_file_path'] = args.pdf_file
    state['file_dir'] = args.output_dir
    node = PdfToMdNode()
    node.process(state)
