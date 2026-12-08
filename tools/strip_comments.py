#!/usr/bin/env python3
"""Remove all inline comments from Python files while preserving docstrings.

Uses Python's tokenize module for safe, syntax-aware comment removal.
"""

import tokenize
import sys
from pathlib import Path
from io import BytesIO


def strip_comments(source: str) -> str:
    """Remove all comments from Python source, preserving docstrings."""
    lines = source.splitlines(keepends=True)
    result_lines = list(lines)

    tokens = tokenize.tokenize(BytesIO(source.encode('utf-8')).readline)

    for tok in tokens:
        # Skip ENCODING token
        if tok.type == tokenize.ENCODING:
            continue

        # Remove COMMENT tokens (inline comments and full-line comments)
        if tok.type == tokenize.COMMENT:
            text = tok.string.strip()
            # Preserve type comments and noqa
            if text.startswith("type:") or text.startswith("noqa"):
                continue

            # Calculate which lines this comment spans
            start_line = tok.start[0] - 1  # 0-indexed
            end_line = tok.end[0] - 1

            if start_line == end_line:
                # Single line comment - remove from # to end of line
                line = result_lines[start_line]
                comment_start = tok.start[1]
                # Find the actual # in the line (might be indented)
                hash_pos = line.find('#', comment_start)
                if hash_pos >= 0:
                    # Check if it's inside a string (shouldn't happen for tokenize.COMMENT)
                    # Keep everything before the comment, rstrip trailing whitespace
                    result_lines[start_line] = line[:hash_pos].rstrip() + '\n'
            else:
                # Multi-line comment (rare in Python, but handle it)
                for i in range(start_line, end_line + 1):
                    if i == start_line:
                        line = result_lines[i]
                        hash_pos = line.find('#', tok.start[1])
                        if hash_pos >= 0:
                            result_lines[i] = line[:hash_pos].rstrip() + '\n'
                    elif i == end_line:
                        line = result_lines[i]
                        # Comment ends on this line - keep everything after
                        end_col = tok.end[1]
                        if end_col < len(line):
                            result_lines[i] = line[end_col:]
                        else:
                            result_lines[i] = ''
                    else:
                        # Middle lines of multi-line comment - remove entirely
                        result_lines[i] = ''

    return ''.join(result_lines)


def process_file(filepath: Path, dry_run: bool = False) -> bool:
    """Process a single Python file."""
    content = filepath.read_text(encoding='utf-8')
    stripped = strip_comments(content)

    if content == stripped:
        return False  # No changes

    if not dry_run:
        filepath.write_text(stripped, encoding='utf-8')
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: strip_comments.py <file_or_dir> [--dry-run]")
        sys.exit(1)

    target = Path(sys.argv[1])
    dry_run = '--dry-run' in sys.argv

    if target.is_file():
        files = [target]
    else:
        files = list(target.rglob('*.py'))

    changed = 0
    for f in files:
        try:
            if process_file(f, dry_run):
                print(f"  {'Would change' if dry_run else 'Changed'}: {f}")
                changed += 1
        except Exception as e:
            print(f"  ERROR processing {f}: {e}", file=sys.stderr)

    print(f"\n{'Would change' if dry_run else 'Changed'} {changed} of {len(files)} files")


if __name__ == '__main__':
    main()