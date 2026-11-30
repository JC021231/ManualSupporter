"""
Assemble the document import graph.

Register workflow nodes.
Define conditional routes.
Connect sequential stages.
Compile the graph for execution.

"""
from langgraph.graph import StateGraph
from langgraph.graph import END
from langgraph.graph.state import CompiledStateGraph

from knowledge.processor.import_processor.nodes.document_split_node import DocumentSplitNode
from knowledge.processor.import_processor.nodes.embedding_trunks_node import EmbeddingTrunksNode
from knowledge.processor.import_processor.nodes.entry_node import EntryNode
from knowledge.processor.import_processor.nodes.import_to_milvus_node import ImportToMilvusNode
from knowledge.processor.import_processor.nodes.md_to_img_node import MdToImgNode
from knowledge.processor.import_processor.nodes.pdf_to_md_node import PdfToMdNode
from knowledge.processor.import_processor.nodes.record_item_name_node import RecordItemNameNode
from knowledge.processor.import_processor.state import ImportGraphState


def import_router(state):
    """
    Choose the next node from the file-type flags in the state.
    Returns:
    """
    if state.get('is_pdf_read_enabled'):
        return 'pdf_to_md_node'
    if state.get('is_md_read_enabled'):
        return 'md_to_img_node'
    return END


def run_import_graph() -> CompiledStateGraph:
    """
    Create the workflow.
    Register nodes.
    Connect the nodes.
    Return the compiled graph.
    Returns:
        state
    """
    # Create the workflow.
    # noinspection PyTypeChecker
    work_flow = StateGraph(state_schema=ImportGraphState)

    # Set the entry point.
    work_flow.set_entry_point('entry_node')

    # Map node names to instances.
    node_name_obj = {
        'entry_node': EntryNode(),
        'md_to_img_node': MdToImgNode(),
        'pdf_to_md_node': PdfToMdNode(),
        'docuemnt_split_node': DocumentSplitNode(),
        'record_item_name': RecordItemNameNode(),
        'embedding_trunks_node': EmbeddingTrunksNode(),
        'import_to_milvus_node': ImportToMilvusNode(),
    }

    # Register the workflow nodes.
    for node_name, node_obj in node_name_obj.items():
        work_flow.add_node(node_name, node_obj)

    # Route PDFs and Markdown files through their respective stages.
    work_flow.add_conditional_edges('entry_node', import_router, {
        'pdf_to_md_node': 'pdf_to_md_node',
        'md_to_img_node': 'md_to_img_node',
        END: END
    })

    # Connect the remaining stages.
    work_flow.add_edge('pdf_to_md_node', 'md_to_img_node')
    work_flow.add_edge('md_to_img_node', 'docuemnt_split_node')
    work_flow.add_edge('docuemnt_split_node', 'record_item_name')
    work_flow.add_edge('record_item_name', 'embedding_trunks_node')
    work_flow.add_edge('embedding_trunks_node', 'import_to_milvus_node')
    work_flow.add_edge('import_to_milvus_node', END)


    compile_state_graph = work_flow.compile()
    return compile_state_graph

import_app = run_import_graph()

if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("input_file", help="PDF or Markdown file")
    parser.add_argument("output_dir", help="Working directory")
    args = parser.parse_args()
    graph_state = {
        'import_file_path': args.input_file,
        'file_dir': args.output_dir
    }
    for event in import_app.stream(graph_state):
        final_state = {}
        for key, value in event.items():
            print(f'Running import node: {key}')
            final_state = value

        print(final_state)
