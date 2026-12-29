"""为分发合并短语句，不改标识符、字面量或控制流。生成前后逐文件比较语法树。"""
import ast
import io
from pathlib import Path
import shutil
import tokenize


def unfold(text, width):
    """合并括号内的短续行，单独保留多行字面量。"""
    src = text.splitlines()
    start = 0
    literal = False
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        row, col = token.start
        if token.type == tokenize.COMMENT:
            src[row-1] = src[row-1][:col].rstrip()
        if token.type == tokenize.STRING and row != token.end[0]:
            literal = True
        if token.type != tokenize.NEWLINE:
            continue
        block, start = src[start:row], row
        if literal:
            literal = False
            while not block[0].strip():
                block.pop(0)
            yield from block
            continue
        line = ''
        for part in block:
            if not part.strip():
                continue
            joined = line.rstrip('\\').rstrip() + ' ' + part.strip()
            if not line or len(joined) > width:
                if line:
                    yield line
                line = part
            else:
                line = joined
        yield line


def compact(text, width):
    lines = list(unfold(text, width))
    tree = ast.parse('\n'.join(lines))
    simple = {}
    suites = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not hasattr(node, 'body') and node.lineno == node.end_lineno:
            simple[node.lineno] = node.col_offset
        for field in ('body', 'orelse', 'finalbody'):
            group = getattr(node, field, None)
            if group and isinstance(group, list) and all(not hasattr(n, 'body') for n in group):
                suites.add((group[0].lineno, group[-1].end_lineno))
    # 先合并同一缩进层级的短语句，再考虑只有一行的 if、for、def 等代码块。
    prev = 0
    for i, line in enumerate(lines, 1):
        indent = len(line) - len(line.lstrip())
        if simple.get(i) != indent or line.startswith(('from ', 'import ', '"""')):
            prev = 0
        elif prev and simple[prev] == indent and len(lines[prev-1]) + len(line.strip()) + 2 <= width:
            lines[prev-1] += '; ' + line.strip()
            lines[i-1] = ''
        else:
            prev = i
    for a, b in sorted(suites):
        if a < 2 or not lines[a-2].endswith(':') or any(lines[a:b]):
            continue
        if simple.get(a) != len(lines[a-1]) - len(lines[a-1].lstrip()):
            continue
        joined = lines[a-2] + ' ' + lines[a-1].strip()
        if len(joined) <= width:
            lines[a-2], lines[a-1] = joined, ''
    if text.startswith('#!'):
        lines.insert(0, text.splitlines()[0])
    result = '\n'.join(filter(None, lines)) + '\n'
    if ast.dump(ast.parse(text)) != ast.dump(ast.parse(result)):
        raise ValueError("紧凑版语法树与源码不一致")
    return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    out = root / 'dist' / '精简源码'
    out.mkdir(parents=True, exist_ok=True)
    modules = ('version', 'wind_geometry', 'speed_labels', 'wind_reader', 'obs_live_wind_reader', 'overlay')
    for name in modules:
        path = root / (name + '.py')
        output = out / path.name
        data = compact(path.read_text('utf-8'), 144)
        output.write_text(data, encoding='utf-8', newline='\n')
        shutil.copymode(path, output)
        print(path.name, len(data.splitlines()))
    for name in ('glyph_bank.npz', 'speed_labels.npz'):
        shutil.copy2(root / name, out)
    shutil.copy2(root / 'packaging' / 'requirements.txt', out)
