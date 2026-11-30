import json
import os
import re
from typing import Tuple, Any, Dict, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledge.processor.import_processor.base import BaseNode, T
from knowledge.processor.import_processor.config import ImportConfig
from knowledge.processor.import_processor.state import ImportGraphState, create_default_state
from knowledge.utils.clients.markdown_util import MarkdownTableLinearizer


class DocumentSplitNode(BaseNode):
    name = 'docuemnt_split_node'

    def __init__(self, config: Optional[ImportConfig] = None):
        super().__init__(config)
        config = self.config

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        Args:
            state:

        Returns:

        """
        # Validate the input.
        md_content, file_title, max_content_length, min_content_length = self._validate_state(state)

        # Split the document at its headings.
        sections: List[Dict[str, Any]] = self._split_by_heading(md_content, file_title)

        # Split long sections and merge short ones.
        sections = self._split_and_merge(sections, max_content_length, min_content_length)

        # Build the final chunks.
        final_trunks = self._assemble_trunks(sections)

        # Save a JSON copy for debugging.
        self._backup(final_trunks, state)

        # Update the workflow state.
        state['trunks'] = final_trunks
        return state


    def _validate_state(self, state: ImportGraphState) -> Tuple[str, str, int, int]:
        self.log_step('step1', 'Validate the Markdown and chunking parameters')
        config = self.config

        md_content = state.get('md_content')
        if md_content:
            md_content = md_content.replace('\r\n','\n').replace('\r','\n')

        file_title = state.get('file_title')

        if config.max_content_length <= 0 or config.min_content_length <= 0 or config.max_content_length < config.min_content_length:
            raise ValueError('Invalid chunk length settings')

        return md_content, file_title, config.max_content_length, config.min_content_length



    def _split_by_heading(self, md_content: str, file_title: str) -> List[Dict[str, Any]]:
        """
        Split the Markdown into sections at its headings.
        Args:
            md_content: Markdown source text.
            file_title: The uploaded document's title.
        Returns:
            A list of sections.
            Each section contains the following fields {
                    'body': '',
                    'title': '',
                    'file-title': '',
                    'parent-title': '',
            }
        """
        sections = []
        body = []
        current_title = ''
        hierarchy = [''] * 7 # Store headings at indexes matching levels 1 through 6.
        current_hierarchy = 0
        hierarchy[0] = file_title

        def _package_section(current_title):
            """
            Package the current section {
                    'body': '',
                    'title': '',
                    'file-title': '',
                    'parent-title': '',
            }
            Returns:
                sections: List[Dict[str, Any]]
            """
            # Keep sections that have a title or body.
            if body or current_title:
                # Build a section record.
                content = '\n'.join(body)
                # Resolve the parent heading.
                parent_title = ''
                for i in range(current_hierarchy-1, -1, -1):
                    # Look up the nearest non-empty ancestor heading.
                    if hierarchy[i]:
                        parent_title = hierarchy[i]
                        break
                    else:
                        continue
                # A level-one heading acts as its own parent.
                if current_hierarchy == 1:
                    parent_title = current_title
                # Use the file title for content before the first heading.
                if not current_title:
                    parent_title = file_title
                    current_title = file_title

                section = {
                    'body': content,
                    'title': current_title,
                    'file_title': file_title,
                    'parent_title': parent_title,
                }
                sections.append(section)

        # Split the Markdown into lines.
        md_lines = md_content.split('\n')

        # Define the heading pattern.
        heading_pattern = re.compile(r'^\s*(#{1,6})\s+(.+)')

        # Scan the Markdown in document order.
        in_fence = False        # Track whether the current line is inside a code fence.
        for md_line in md_lines:
        # Track backtick and tilde fences so code can contain literal headings.
            if md_line.strip().startswith("'''") or md_line.strip().startswith('~~~'):
                in_fence = not in_fence

            # Recognize headings only outside a code fence.
            match = heading_pattern.match(md_line) if not in_fence else None
            if match:
                # Finish the current section before starting the next one.
                _package_section(current_title)
                # Update the heading at the current level.
                hierarchy[len(match.group(1))] = md_line
                current_hierarchy = len(match.group(1))
                # Clear headings below the current level.
                for i in range(current_hierarchy+1, 7):
                    hierarchy[i] = ''
                # Start the new section and clear its body.
                current_title = md_line
                body = []
            # Append regular text and fenced code to the body.
            else:
                body.append(md_line)
        # Save the final section after the scan.
        _package_section(current_title)

        return sections

    def _split_and_merge(self, sections: List[Dict[str, Any]], max_content_length: int, min_content_length: int) -> List[Dict[str, Any]]:
        """
        Split long sections and merge short sections.
        Args:
            sections: Sections produced by splitting at headings.
            max_content_length: Maximum combined title and body length before splitting.
            min_content_length: Target minimum length when merging sections with the same parent heading.
        Returns:

        """
        current_sections = []
        # Split long sections.
        for section in sections:
            current_section = self._split_large_section(section, max_content_length, min_content_length)
            current_sections.extend(current_section)        # Append all sections produced by splitting.
        # Merge short sections.
        current_sections = self._merge_short_section(current_sections, max_content_length, min_content_length)

        return current_sections

    def _split_large_section(self, section: Dict[str, Any], max_content_length: int, min_content_length: int) -> List[Dict[str, Any]]:
        """
        Split an oversized section.
        Args:
            section: The current section.
            max_content_length: Maximum combined title and body length before splitting.
            min_content_length: Target minimum length for a section.
        Returns:
            List[Dict[str, Any]]
        """
        # Read the section content.
        body = section.get('body')
        title = section.get('title')
        file_title = section.get('file_title')
        parent_title = section.get('parent_title')

        # Determine the heading prefix.
        title = f'{title}\n\n'

        # Convert tables to text before splitting.
        if '<table>' in body:
            self.logger.info('Converting document tables to text')
            body = MarkdownTableLinearizer.process(body)
            section['body'] = body

        # Check the section's total length.
        total_length = len(body) + len(title)
        if total_length <= max_content_length:
            return [section]

        # Split only the body using the recursive text splitter.
        body_max_length = max_content_length - len(title)
        separators = ['\n\n','\n','。','，','？','！','：','.',',',' ','']
        splitter = RecursiveCharacterTextSplitter(chunk_size=body_max_length,
                                                  chunk_overlap=0,
                                                  separators=separators,
                                                  keep_separator=True)
        docs = splitter.split_text(body)

        # A single result means the body was kept as one piece.
        if len(docs) == 1:
            return [section]

        # Build a section for each piece.
        sections = []
        for index, content in enumerate(docs):
            new_sections = {
                'body': content,
                'title': f'{title}_{index + 1}',
                'parent_title': title,
                'file_title': file_title,
            }
            sections.append(new_sections)
        return sections




    def _merge_short_section(self, current_sections: List[Dict[str, Any]], max_content_length: int, min_content_length: int) \
            -> List[Dict[str, Any]]:
        """
        Merge short sections produced by either splitting pass.
        Accumulate adjacent sections in order.
        Merge only when the current section is short and both have the same parent heading.
        Args:
            current_sections: Sections after splitting oversized sections.
            max_content_length:
            min_content_length:
        Returns:
            The merged sections.
        """
        # Start with the first section.
        current_section = current_sections[0]
        final_sections = []

        # Scan the remaining sections.
        for next_section in current_sections[1:]:
            # Check whether the next section shares the same parent.
            same_parent = current_section.get('parent_title') == next_section.get('parent_title')
            # Check whether the current section is shorter than the target.
            if same_parent and len(current_section.get('body')) < min_content_length:
                # Join the bodies and use their common parent as the title.
                current_section['body'] = current_section['title'] + '\n\n' + current_section['body'] + '\n\n' + next_section['title'] + '\n\n' + next_section['body']
                current_section['title'] = current_section['parent_title']
            else:
                # Finish the current section when the next section cannot be merged.
                # Sections are ordered by their headings in the source document.
                # Later sections may start a different heading group.
                # Append the completed section.
                final_sections.append(current_section)
                # Advance to the next section.
                current_section = next_section
        # Append the last section.
        final_sections.append(current_section)

        return final_sections

    def _assemble_trunks(self, current_sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Build the final document chunks.
        Args:
            current_sections:
        Returns:

        """
        final_trunks = []
        for section in current_sections:
            body = section.get('body')
            title = section.get('title')
            file_title = section.get('file_title')
            parent_title = section.get('parent_title')
            content = f'{title}\n\n{body}'
            final_trunks.append({
                'body': content,
                'title': title,
                'file_title': file_title,
                'parent_title': parent_title,
            })
        self.logger.info(f'Created {len(final_trunks)} document chunks')
        return final_trunks

    def _backup(self, final_trunk, state: ImportGraphState):
        """
        Save the chunks as a JSON backup.
        Args:
            final_trunk:
        Returns:
        """
        file_dir = state.get('file_dir')
        if not file_dir:
            return
        try:
            os.makedirs(file_dir, exist_ok=True)   # Reuse an existing output directory.
            output_path = os.path.join(file_dir, 'trunks.json')
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(final_trunk, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f'Could not save the chunk backup: {e}')



if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("markdown_file", help="Markdown file")
    parser.add_argument("output_dir", help="Directory for the chunk backup")
    args = parser.parse_args()
    state = create_default_state(md_path = args.markdown_file)
    with open(state['md_path'], 'r', encoding='utf-8') as f:
        md_content = f.read()
    state['md_content'] = md_content
    state['file_title'] = '万用表RS-12的使用'
    state['file_dir'] = args.output_dir
    DocumentSplitNode().process(state)
