"""Apply LLM edits written as SEARCH/REPLACE blocks (paper section 2.3) to the evolve block.

Only the text between EVOLVE-BLOCK-START and EVOLVE-BLOCK-END can change; the
skeleton around it (the run_packing entry point) is kept from the parent program.
"""
from __future__ import annotations

import re

START = '# EVOLVE-BLOCK-START'
END = '# EVOLVE-BLOCK-END'
_DIFF = re.compile(r'<{7} SEARCH[ \t]*\n(.*?)\n?={7}[ \t]*\n(.*?)\n?>{7} REPLACE', re.S)
_FENCE = re.compile(r'```(?:python|py)?[ \t]*\n(.*?)```', re.S)


def split_program(code):
    """Return (prefix, block, suffix); prefix ends with START, suffix starts with END."""
    if code.count(START) != 1 or code.count(END) != 1 or code.index(START) > code.index(END):
        raise ValueError('program must contain exactly one EVOLVE-BLOCK-START/END pair')
    head, rest = code.split(START, 1)
    block, tail = rest.split(END, 1)
    return head + START, block, END + tail


def evolve_block(code):
    return split_program(code)[1].strip('\n')


def _replace_once(block, search, replace):
    if search in block:
        return block.replace(search, replace, 1)
    # Fallback: the model often drops trailing spaces. Match line by line ignoring them.
    block_lines, search_lines = block.split('\n'), [line.rstrip() for line in search.split('\n')]
    stripped = [line.rstrip() for line in block_lines]
    for index in range(len(stripped) - len(search_lines) + 1):
        if stripped[index:index + len(search_lines)] == search_lines:
            return '\n'.join(block_lines[:index] + replace.split('\n') + block_lines[index + len(search_lines):])
    first = search.strip().split('\n')[0][:80]
    raise ValueError(f'SEARCH text not found in the evolve block (starts with: {first!r})')


def _block_from(text):
    """Take the new evolve-block contents out of a replacement that restates the whole file."""
    text = '\n'.join(line for line in text.split('\n') if not line.strip().startswith('```'))
    if START in text and END in text and text.index(START) < text.index(END):
        text = text.split(START, 1)[1].split(END, 1)[0]
    else:
        text = text.replace(START, '').replace(END, '').split('def run_packing')[0]
    if 'def construct_packing' not in text:
        raise ValueError('rewrite does not define construct_packing')
    return '\n' + text.strip('\n') + '\n'


def apply_response(parent_code, response_text):
    """Return (child_code, kind) where kind is 'diff' or 'rewrite'; raise ValueError if unusable.

    Accepted, in this order:
    1. SEARCH/REPLACE blocks whose SEARCH text lies inside the evolve block     -> 'diff'
    2. a SEARCH/REPLACE block that restates the whole file (models often do)    -> 'rewrite'
    3. an unterminated block: everything after the first ======= is the new file -> 'rewrite'
    4. a fenced code block that defines construct_packing                        -> 'rewrite'
    """
    prefix, block, suffix = split_program(parent_code)
    edits = _DIFF.findall(response_text)
    kind = 'diff'
    if edits:
        for search, replace in edits:
            if not search.strip():
                raise ValueError('empty SEARCH block')
            if START in search or 'def run_packing' in search:
                block, kind = _block_from(replace), 'rewrite'
            else:
                block = _replace_once(block, search, replace)
    elif '<<<<<<< SEARCH' in response_text and re.search(r'\n={7}[ \t]*\n', response_text):
        replacement = re.split(r'\n={7}[ \t]*\n', response_text, maxsplit=1)[1]
        block, kind = _block_from(replacement.split('>>>>>>> REPLACE')[0]), 'rewrite'
    else:
        candidates = [text for text in _FENCE.findall(response_text) if 'def construct_packing' in text]
        if not candidates:
            raise ValueError('response has neither SEARCH/REPLACE blocks nor a full construct_packing rewrite')
        block, kind = _block_from(max(candidates, key=len)), 'rewrite'
    if START in block or END in block:
        raise ValueError('edit must not add EVOLVE-BLOCK markers')
    child = prefix + block + suffix
    if child == parent_code:
        raise ValueError('edit does not change the program')
    return child, kind
