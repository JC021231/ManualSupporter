from pathlib import Path

from knowledge.processor.import_processor.base import BaseNode
from knowledge.processor.import_processor.exceptions import StateFieldError, ValidationError
from knowledge.processor.import_processor.state import ImportGraphState


class EntryNode(BaseNode):
    name = 'entry_node'
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        Determine the import path from the uploaded file extension.
        Args:
            state:

        Returns:

        """
        # Resolve the uploaded file.
        import_file_path = state.get('import_file_path', '')
        if not import_file_path:
            raise StateFieldError(node_name=self.name, field_name='import_file_path')

        import_file_path_obj = Path(import_file_path)
        if not import_file_path_obj.exists():
            raise StateFieldError(node_name=self.name, field_name='import_file_path')

        # Read the file extension.
        if import_file_path_obj.suffix == '.pdf':
            state['is_pdf_read_enabled'] = True
        elif import_file_path_obj.suffix == '.md':
            state['is_md_read_enabled'] = True
        else:
            self.logger.error(f'Unsupported file type for {import_file_path_obj.name}')
            raise ValidationError(node_name=self.name, message=f'Unsupported file type for {import_file_path_obj.name}')

        # Get the file title without the extension.
        file_title = import_file_path_obj.stem
        state['file_title'] = file_title

        return state
