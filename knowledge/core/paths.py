import os

# Base directory of the knowledge package.
KNOWLEDGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

# Local staging directory.
LOCAL_BASE_DIR = os.path.join(KNOWLEDGE_ROOT, 'temp_data')

# Static frontend assets.
FRONT_PAGE_DIR = os.path.join(KNOWLEDGE_ROOT, 'front')

def get_local_base_dir():
    return LOCAL_BASE_DIR
def get_front_page_dir():
    return FRONT_PAGE_DIR
