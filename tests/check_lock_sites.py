#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

# Verify that every container lock guard declaration in the cuSTL headers is
# wrapped by a warp-serialized lock macro, that a device warp-lock block does
# not contain a return, and that a return wrapper is the last statement of its
# function. This is a source-level release check; it does not replace the
# runtime concurrency tests.

from pathlib import Path
import re
import sys

MACRO_PASCAL = 'CU_STL_DETAIL_PASCAL_WARP_LOCKED'
MACRO_RETURN = 'CU_STL_DETAIL_PASCAL_WARP_LOCKED_RETURN'
MACRO_HOST = 'CU_STL_DETAIL_HOST_LOCKED'
GUARD = re.compile(r'\bdetail::(?:lock_guard|dual_lock)\s+[A-Za-z_]\w*\s*\(')
INVOCATION = re.compile(
    r'\b(' + MACRO_RETURN + '|' + MACRO_PASCAL + '|' + MACRO_HOST + r')\s*\(')
RETURN = re.compile(r'\breturn\b')
ANNOTATION = re.compile(r'^\s*(__host__|__device__)')


def strip_comments_strings(text):
    out = []
    i = 0
    n = len(text)
    state = 'code'
    while i < n:
        c = text[i]
        if state == 'code':
            if c == '/' and i + 1 < n and text[i + 1] == '/':
                state = 'line'
                out.append(' ')
                i += 1
                continue
            if c == '/' and i + 1 < n and text[i + 1] == '*':
                state = 'block'
                out.append(' ')
                i += 1
                continue
            if c == '"':
                state = 'string'
                out.append(' ')
                i += 1
                continue
            if c == "'":
                state = 'char'
                out.append(' ')
                i += 1
                continue
            out.append(c)
            i += 1
            continue
        if state == 'line':
            if c == '\n':
                state = 'code'
                out.append('\n')
            else:
                out.append(' ')
            i += 1
            continue
        if state == 'block':
            if c == '*' and i + 1 < n and text[i + 1] == '/':
                state = 'code'
                out.append('  ')
                i += 2
                continue
            out.append('\n' if c == '\n' else ' ')
            i += 1
            continue
        if state in ('string', 'char'):
            if c == '\\':
                out.append('  ' if i + 1 < n else ' ')
                i += 2
                continue
            if (state == 'string' and c == '"') or (state == 'char' and c == "'"):
                state = 'code'
                out.append(' ')
                i += 1
                continue
            out.append('\n' if c == '\n' else ' ')
            i += 1
            continue
    return ''.join(out)


def line_number(text, pos):
    return text.count('\n', 0, pos) + 1


def matching_delimiter(text, open_pos, open_char, close_char, errors, path,
                       what):
    depth = 0
    for pos in range(open_pos, len(text)):
        if text[pos] == open_char:
            depth += 1
        elif text[pos] == close_char:
            depth -= 1
            if depth == 0:
                return pos
    errors.append(f'{path}:{line_number(text, open_pos)}: unterminated {what}')
    return None


def find_annotation(clean, pos):
    cursor = pos
    while True:
        line_start = clean.rfind('\n', 0, cursor) + 1
        line_end = clean.find('\n', line_start)
        if line_end == -1:
            line_end = len(clean)
        line = clean[line_start:line_end]
        if ANNOTATION.match(line):
            return line_start, line.strip()
        if line_start == 0:
            return None, None
        cursor = line_start - 1


def function_close(clean, annotation_start, errors, path):
    open_brace = clean.find('{', annotation_start)
    if open_brace < 0:
        errors.append(
            f'{path}:{line_number(clean, annotation_start)}: annotated '
            'function has no body')
        return None
    return matching_delimiter(clean, open_brace, '{', '}', errors, path,
                              'function body')


def top_level_comma(text, begin, end):
    paren_depth = 0
    brace_depth = 0
    for pos in range(begin, end):
        c = text[pos]
        if c == '(':
            paren_depth += 1
        elif c == ')':
            paren_depth -= 1
        elif c == '{':
            brace_depth += 1
        elif c == '}':
            brace_depth -= 1
        elif c == ',' and paren_depth == 0 and brace_depth == 0:
            return pos
    return None


def parse_wrapper_block(clean, open_pos, close_pos, name, errors, path):
    """Return (block_open, block_close, semicolon_pos) for one invocation."""
    if name == MACRO_RETURN:
        type_comma = top_level_comma(clean, open_pos + 1, close_pos)
        if type_comma is None:
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: {MACRO_RETURN} must '
                'take a return type, a lock guard, and a braced critical '
                'section')
            return None, None, None
        type_arg = clean[open_pos + 1:type_comma].strip()
        if not (type_arg.startswith('(') and type_arg.endswith(')') and
                len(type_arg) > 2):
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: {MACRO_RETURN} '
                'return type must be wrapped in parentheses')
        block_comma = top_level_comma(clean, type_comma + 1, close_pos)
        if block_comma is None:
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: {MACRO_RETURN} must '
                'take a return type, a lock guard, and a braced critical '
                'section')
            return None, None, None
        block_open = block_comma + 1
        while block_open < close_pos and clean[block_open].isspace():
            block_open += 1
        if block_open >= close_pos or clean[block_open] != '{':
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: {MACRO_RETURN} '
                'last argument must be a braced critical section')
            return None, None, None
        block_close = matching_delimiter(clean, block_open, '{', '}', errors,
                                         path, 'return wrapper block')
        if block_close is None:
            return None, None, None
        trailing = block_close + 1
        while trailing < close_pos and clean[trailing].isspace():
            trailing += 1
        if trailing != close_pos:
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: {MACRO_RETURN} '
                'critical section must be the last argument')
            return None, None, None
        semicolon = close_pos + 1
        while semicolon < len(clean) and clean[semicolon].isspace():
            semicolon += 1
        if semicolon >= len(clean) or clean[semicolon] != ';':
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: {MACRO_RETURN} '
                'invocation must be followed by a semicolon')
            return None, None, None
        return block_open, block_close, semicolon
    block_open = close_pos + 1
    while block_open < len(clean) and clean[block_open].isspace():
        block_open += 1
    if block_open >= len(clean) or clean[block_open] != '{':
        errors.append(
            f'{path}:{line_number(clean, open_pos)}: warp-lock invocation is '
            'not followed by a braced block')
        return None, None, None
    block_close = matching_delimiter(clean, block_open, '{', '}', errors, path,
                                     'warp-lock block')
    if block_close is None:
        return None, None, None
    return block_open, block_close, None


def check_file(path, errors):
    text = path.read_text()
    clean = strip_comments_strings(text)
    invocations = []
    guard_matches = list(GUARD.finditer(clean))
    guard_count = len(guard_matches)
    for match in INVOCATION.finditer(clean):
        start = match.start()
        name = match.group(1)
        line_start = clean.rfind('\n', 0, start) + 1
        if re.match(r'^\s*#\s*define', clean[line_start:start]):
            continue
        open_paren = clean.find('(', match.start())
        close_paren = matching_delimiter(clean, open_paren, '(', ')', errors,
                                         path, 'warp-lock invocation')
        if close_paren is None:
            continue
        block_open, block_close, semicolon = parse_wrapper_block(
            clean, open_paren, close_paren, name, errors, path)
        annotation_start, annotation = find_annotation(clean, start)
        if annotation is None:
            errors.append(
                f'{path}:{line_number(clean, start)}: {name} is not inside an '
                'annotated host/device function')
        else:
            host_only = ('__host__' in annotation and
                         '__device__' not in annotation)
            if name == MACRO_HOST and not host_only:
                errors.append(
                    f'{path}:{line_number(clean, start)}: {MACRO_HOST} used '
                    'in a device-capable function')
            elif name in (MACRO_PASCAL, MACRO_RETURN) and host_only:
                errors.append(
                    f'{path}:{line_number(clean, start)}: {name} used in a '
                    '__host__-only function')
        if block_open is not None and block_close is not None:
            body = clean[block_open:block_close]
            if name == MACRO_PASCAL and RETURN.search(body):
                errors.append(
                    f'{path}:{line_number(clean, block_open)}: '
                    f'{MACRO_PASCAL} critical section contains a return; use '
                    f'{MACRO_RETURN}')
            if name == MACRO_RETURN and annotation is not None:
                close_brace = function_close(clean, annotation_start, errors,
                                             path)
                if close_brace is not None and semicolon is not None:
                    after = semicolon + 1
                    while after < len(clean) and clean[after].isspace():
                        after += 1
                    if after != close_brace:
                        errors.append(
                            f'{path}:{line_number(clean, start)}: '
                            f'{MACRO_RETURN} must be the last statement of its '
                            'function')
        invocations.append((open_paren, close_paren, name))
    for match in guard_matches:
        if not any(open_pos < match.start() < close_pos
                   for open_pos, close_pos, _ in invocations):
            errors.append(
                f'{path}:{line_number(clean, match.start())}: bare '
                'detail::lock_guard/dual_lock declaration outside a lock '
                'wrapper')
    for open_pos, close_pos, _ in invocations:
        if not any(open_pos < match.start() < close_pos
                   for match in guard_matches):
            errors.append(
                f'{path}:{line_number(clean, open_pos)}: warp-lock invocation '
                'has no lock-guard declaration')
    plain_count = sum(1 for _, _, name in invocations if name == MACRO_PASCAL)
    return_count = sum(1 for _, _, name in invocations if name == MACRO_RETURN)
    host_count = sum(1 for _, _, name in invocations if name == MACRO_HOST)
    return plain_count, return_count, host_count, guard_count


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(__file__).resolve().parent.parent / 'include')
    files = sorted(p for p in root.rglob('*') if p.is_file())
    errors = []
    total_plain = 0
    total_return = 0
    total_host = 0
    total_guards = 0
    for path in files:
        plain, returning, host, guards = check_file(path, errors)
        total_plain += plain
        total_return += returning
        total_host += host
        total_guards += guards
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        print(f'lock-site check failed: {len(errors)} error(s)', file=sys.stderr)
        return 1
    total = total_plain + total_return + total_host
    print(f'lock-site check passed: {total_guards} guard declarations in '
          f'{total} wrapper invocations '
          f'({total_plain} device warp-lock, {total_return} device '
          f'warp-lock return, {total_host} host-only)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
