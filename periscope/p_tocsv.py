"""Read the cut-down CSV stream on stdin, write one parquet per plate.

Writes INCREMENTALLY via ParquetWriter rather than accumulating the whole plate and concatenating
(which doubles peak memory at the concat, and string columns are Python objects in pandas).
String columns are cast to dictionary type, which is both smaller and faster downstream.
"""
import sys, time
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

out, plate = sys.argv[1], sys.argv[2]
STR = ('Metadata_Foci_plate', 'Metadata_Foci_well', 'Metadata_Foci_Barcode_MatchedTo_GeneCode',
       'Metadata_Foci_Barcode_MatchedTo_Barcode', 'Metadata_Foci_Cell_Quality')
t0 = time.time(); n = 0; w = None; schema = None
try:
    for ch in pd.read_csv(sys.stdin, chunksize=2_000_000, low_memory=False):
        for c in ch.columns:
            if c in STR:
                ch[c] = ch[c].astype('category')
            elif ch[c].dtype == 'float64':
                ch[c] = ch[c].astype('float32')
        t = pa.Table.from_pandas(ch, preserve_index=False)
        if w is None:
            schema = t.schema
            w = pq.ParquetWriter(out, schema, compression='zstd')
        else:
            t = t.cast(schema)
        w.write_table(t)
        n += len(ch)
        print(f'  {plate}: {n:,} rows [{time.time()-t0:.0f}s]', flush=True)
finally:
    if w is not None:
        w.close()
print(f'{plate}: WROTE {n:,} rows -> {out} [{time.time()-t0:.0f}s]', flush=True)
