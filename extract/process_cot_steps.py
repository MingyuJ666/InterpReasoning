# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import re
from typing import Dict, List, Union

def parse_cot_steps(cot_string: str) -> List[Dict[str, Union[str, int, None]]]:
    """
    Parse chain of thought string into step-level components.

    Args:
        cot_string: The chain of thought reasoning string

    Returns:
        List of dictionaries, each containing:
        - step_number: int (0 for initial text, then numbered steps)
        - content: str (the full step content)
    """

    steps = []
    lines = cot_string.strip().split('\n')

    # Patterns for numbered steps
    numbered_step_pattern = r'^(\d+)\.\s*(.+)$'
    markdown_step_pattern = r'^##\s*Step\s*(\d+):\s*(.+)$'

    # First, collect all initial text before numbered steps
    initial_text_lines = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # If we hit a numbered step (either format), stop collecting initial text
        if (re.match(numbered_step_pattern, line) or
            re.match(markdown_step_pattern, line, re.IGNORECASE)):
            break

        initial_text_lines.append(line)
        i += 1

    # Add initial text as step 0 if it exists
    if initial_text_lines:
        steps.append({
            'step_number': 0,
            'content': '\n'.join(initial_text_lines)
        })

    # Process numbered steps
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # Check for numbered steps (both formats)
        numbered_match = re.match(numbered_step_pattern, line)
        markdown_match = re.match(markdown_step_pattern, line, re.IGNORECASE)

        step_match = numbered_match or markdown_match
        if step_match:
            step_num = int(step_match.group(1))

            # Collect all content for this step
            step_content_lines = [line]
            j = i + 1

            # Look ahead for content that belongs to this step
            while j < len(lines):
                next_line = lines[j].strip()
                if not next_line:
                    j += 1
                    continue

                # If we hit another numbered step (either format), stop
                if (re.match(numbered_step_pattern, next_line) or
                    re.match(markdown_step_pattern, next_line, re.IGNORECASE)):
                    break

                # If we hit a conclusion line (starts with "Therefore" or contains "final result"), stop
                if (next_line.lower().startswith('therefore') or
                    'final result' in next_line.lower() or
                    'final answer' in next_line.lower()):
                    break

                # Include this line as part of the current step
                step_content_lines.append(next_line)
                j += 1

            steps.append({
                'step_number': step_num,
                'content': '\n'.join(step_content_lines)
            })

            i = j
        else:
            # Handle any remaining text (like conclusion lines)
            remaining_lines = [line]
            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                if next_line:
                    remaining_lines.append(next_line)
                j += 1

            if remaining_lines:
                # Find the next available step number
                next_step_num = max([s['step_number'] for s in steps if s['step_number'] is not None], default=0) + 1
                steps.append({
                    'step_number': next_step_num,
                    'content': '\n'.join(remaining_lines)
                })
            break

    return steps
