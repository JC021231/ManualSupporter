"""

State types for the import workflow.



Defines the workflow state and helpers for initializing it.

"""

from typing import TypedDict, List

import copy


class ImportGraphState(TypedDict, total=False):


    """

    Document import graph state.



    Contains the data passed between import stages.

    """

    # Task identity

    task_id: str  # Task ID used for tracking and browser progress.

    # Input type flags

    is_md_read_enabled: bool  # Whether to read Markdown.

    is_pdf_read_enabled: bool  # Whether to convert a PDF.

    # File paths

    import_file_path: str  # Uploaded file path.
    # import_file_path = os.path.join(file_dir, file.filename)

    file_dir: str  # Working directory for this import.
    # The base directory is organized by date.
    #         base_dir  = os.path.join(get_local_base_dir(), datetime.now().strftime("%Y%m%d"))
    # The task ID identifies a directory under the date directory.
    #         file_dir = os.path.join(base_dir, task_id)
    #         if not Path(base_dir).exists():
    #             os.mkdir(base_dir)
    #         if not Path(file_dir).exists():
    #             os.mkdir(file_dir)

    pdf_path: str  # PDF file path.

    md_path: str  # Converted Markdown file path.
    # The document's output directory contains full.md.

    # File metadata

    file_title: str  # File title without its extension.

    item_name: str  # Identified product name.

    # Intermediate data

    md_content: str  # Markdown document contents.

    trunks: List  # Document chunks.

    # Default state




GRAPH_DEFAULT_STATE: ImportGraphState = {

    "task_id": "",

    "is_pdf_read_enabled": False,

    "is_md_read_enabled": False,

    "file_dir": "",

    "import_file_path": "",

    "pdf_path": "",

    "md_path": "",

    "file_title": "",

    "md_content": "",

    "trunks": [],

    "item_name": "",

}


def create_default_state(**overrides) -> ImportGraphState:
    """
    Create a fresh state with optional field overrides.

    Args:
        **overrides: Fields to override.

    Returns:
        A new state instance.

    Examples:
        >>> state = create_default_state(task_id="task_001", local_file_path="doc.pdf")
    """
    state = copy.deepcopy(GRAPH_DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> ImportGraphState:
    """
    Get a copy of the default state.

    Returns:
        An independent copy of the default state.
    """
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
