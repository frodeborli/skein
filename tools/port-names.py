#!/usr/bin/env python3
"""Renames the PHP API of ext-buffers-graph/-onnx/-iree and buffers-std (namespace Buffers\\) to php-skein's (Skein\\) in PHP sources and
phpt tests. ext-buffers' own classes (Buffer, Tensor, DType, Shape, TensorInterface, devices) stay in Buffers\\.
usage: port-names.py FILE...   (rewrites in place)"""
import re, sys

SKEIN_CLASSES = {'Expression', 'Input', 'Graph', 'Op'}
SUBNS = ('onnx', 'iree', 'safetensors', 'models', 'tokenizers')

def fix_use_group(m):
    names = [n.strip() for n in m.group(1).split(',') if n.strip()]
    sk = [n for n in names if n.split(' as ')[0] in SKEIN_CLASSES]
    bu = [n for n in names if n.split(' as ')[0] not in SKEIN_CLASSES]
    out = []
    if bu: out.append('use Buffers\\{' + ', '.join(bu) + '};' if len(bu) > 1 else 'use Buffers\\' + bu[0] + ';')
    if sk: out.append('use Skein\\{' + ', '.join(sk) + '};' if len(sk) > 1 else 'use Skein\\' + sk[0] + ';')
    return '\n'.join(out)

def port(s):
    s = re.sub(r'use function Buffers\\', r'use function Skein\\', s)
    s = re.sub(r'^use Buffers\\\{([^}]*)\};', fix_use_group, s, flags=re.M)
    s = re.sub(r'^use Buffers\\(Expression|Input|Graph|Op);', r'use Skein\\\1;', s, flags=re.M)
    for ns in SUBNS:
        s = s.replace('Buffers\\' + ns + '\\', 'Skein\\' + ns + '\\').replace('Buffers\\\\' + ns + '\\\\', 'Skein\\\\' + ns + '\\\\')
        s = s.replace('namespace Buffers\\' + ns, 'namespace Skein\\' + ns)
    s = re.sub(r'(?<![a-zA-Z_])Buffers\\(\\?)(Expression|Input|Graph|Op)\b', r'Skein\\\1\2', s)
    s = re.sub(r'(?<![a-zA-Z_])Buffers\\(\\?)([a-z_][a-z0-9_]*)\b(?!\\)', lambda m: 'Skein\\' + m.group(1) + m.group(2) if m.group(2) not in ('onnx', 'iree') else m.group(0), s)
    s = s.replace("extension_loaded('buffers_graph_test')", "extension_loaded('skein_test')")
    s = s.replace("extension_loaded('buffers_graph')", "extension_loaded('skein')")
    s = s.replace("extension_loaded('buffers_onnx')", "extension_loaded('skein')")
    s = s.replace("extension_loaded('buffers_iree')", "extension_loaded('skein')")
    s = s.replace('buffers_graph.backend', 'skein.backend').replace('buffers_graph_test.priority', 'skein_test.priority')
    s = s.replace('functions of the Buffers namespace', 'functions of the Skein namespace').replace('Buffers.Graph::', 'Skein.Graph::')
    s = s.replace('needs the buffers_graph_test extension', 'needs the skein_test extension')
    return s

for f in sys.argv[1:]:
    t = open(f).read()
    n = port(t)
    if n != t: open(f, 'w').write(n)
