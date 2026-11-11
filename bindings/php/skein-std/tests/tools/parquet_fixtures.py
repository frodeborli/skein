"""Parquet fixtures for ParquetFile (ParquetTest.php): one small table written by pyarrow in every combination the reader claims (uncompressed,
snappy, gzip; dictionary or plain; data pages v1 and v2), with nulls, every supported type and enough rows for several RLE / bit-packed runs; the
table's values as JSON; and a ZSTD file, which the reader must refuse with a message. Run: python -I parquet_fixtures.py <dir>"""
import json, os, sys
import pyarrow as pa, pyarrow.parquet as pq

out = sys.argv[1]
n = 3000
words = ['alpha', 'beta', 'gamma', 'delta', '', 'é ü ✓', 'x' * 300]
cols = {
    'text': [None if i % 7 == 3 else words[(i * 5) % len(words)] + str(i % 13) for i in range(n)],
    'label': [words[i % 3] for i in range(n)],                     # (required, few distinct values: long dictionary runs)
    'i32': pa.array([None if i % 11 == 0 else i * 37 - 50000 for i in range(n)], pa.int32()),
    'i64': pa.array([i * 1234567891 - 2 ** 40 for i in range(n)], pa.int64()),
    'f32': pa.array([None if i % 5 == 1 else i / 8 for i in range(n)], pa.float32()),
    'f64': pa.array([i / 3 for i in range(n)], pa.float64()),
    'flag': pa.array([None if i % 9 == 4 else i % 3 == 0 for i in range(n)], pa.bool_()),
}
schema = pa.schema([pa.field('text', pa.string()), pa.field('label', pa.string(), nullable=False), pa.field('i32', pa.int32()), pa.field('i64', pa.int64(), nullable=False),
                    pa.field('f32', pa.float32()), pa.field('f64', pa.float64(), nullable=False), pa.field('flag', pa.bool_())])
t = pa.table(cols, schema=schema)
for comp in ['none', 'snappy', 'gzip']:
    for dic in [True, False]:
        for v in ['1.0', '2.0']:
            pq.write_table(t, os.path.join(out, f'{comp}-{"dict" if dic else "plain"}-v{v[0]}.parquet'), compression=comp, use_dictionary=dic,
                           data_page_version=v, row_group_size=1100, data_page_size=4096)
pq.write_table(t.slice(0, 10), os.path.join(out, 'zstd.parquet'), compression='zstd')
json.dump({k: [x if not isinstance(x, float) else x for x in t.column(k).to_pylist()] for k in t.column_names}, open(os.path.join(out, 'table.json'), 'w'))
print('written', out, pa.__version__)
