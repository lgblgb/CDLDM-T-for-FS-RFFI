"""Prepare ORACLE splits and export support indices."""
import argparse
import json
from pathlib import Path
import numpy as np
from config import SOURCE, TARGET, SOURCE_SPLIT, TARGET_SPLITS, IQ_LEN, SHOTS, RUNS, SEEDS, DISTANCE_FT, DEVICES

TYPES = {'cf32_le':'<c8','cf32_be':'>c8','cf64_le':'<c16','cf64_be':'>c16'}

def support_indices(shot, run, partition='P1'):
    if partition not in DEVICES or (partition=='P2' and shot!=5) or shot not in SHOTS or not 0 <= run < RUNS:
        raise ValueError('Unsupported shot/run')
    rng = np.random.RandomState(SEEDS[shot][run])
    start, stop = TARGET_SPLITS['pool'][1:]
    result = {}
    for device in DEVICES[partition][1]:
        ids = np.arange(start, stop, dtype=np.int64)
        rng.shuffle(ids)
        result[device] = ids[:shot].tolist()
    return result

def resolve_draw(shot, run, partition, index_file=None):
    if index_file is None:
        return support_indices(shot, run, partition), 'protocol_generated'
    record = json.loads(index_file.read_text(encoding='utf-8'))
    if 'draws' in record:
        if record.get('partition') != partition or record.get('index_base') != 0:
            raise ValueError('Index manifest must match the partition and use zero-based indices')
        matches = [row for row in record['draws'].get(str(shot), []) if row.get('run') == run]
        if len(matches) != 1:
            raise ValueError('Expected one record for the requested shot and run')
        record = dict(matches[0], partition=partition, shot=shot)
    if any(record.get(k) != v for k, v in
           dict(partition=partition, shot=shot, run=run, seed=SEEDS[shot][run]).items()):
        raise ValueError('Index record does not match partition, shot, run and seed')
    indices = record.get('indices')
    if not isinstance(indices, dict) or set(indices) != set(DEVICES[partition][1]):
        raise ValueError('Index record must cover exactly the target devices')
    _, lo, hi = TARGET_SPLITS['pool']
    for device, rows in indices.items():
        if (not isinstance(rows, list) or len(rows) != shot
                or any(type(i) is not int or not lo <= i < hi for i in rows)
                or len(set(rows)) != shot):
            raise ValueError(f'Invalid support indices for {device}')
    return indices, 'user_supplied'


def manifest(partition='P1'):
    return {'partition': partition, 'index_base': 0,
            'provenance': 'protocol_generated',
            'index_unit': '1024-complex-sample segment within device/run1',
            'draws': {str(k): [{'run': r, 'seed': SEEDS[k][r],
                               'indices': support_indices(k, r, partition)}
                              for r in range(RUNS)] for k in (SHOTS if partition == 'P1' else (5,))}}


def decode(root, device, run, rows, dtype='auto'):
    stem = f'WiFi_air_X310_{device}_{DISTANCE_FT}ft_run{run}'
    path = root / (stem + '.sigmf-data')
    if not path.is_file():
        path = root / f'{DISTANCE_FT}ft' / (stem + '.sigmf-data')
    data_type = dtype
    if dtype == 'auto':
        meta = path.with_suffix('.sigmf-meta')
        data_type = json.loads(meta.read_text(encoding='utf-8-sig'))['global']['core:datatype']
    if data_type not in TYPES:
        raise ValueError(f'Unsupported core:datatype {data_type!r}; verify encoding: {path}')
    dt = np.dtype(TYPES[data_type])
    if path.stat().st_size % dt.itemsize:
        raise ValueError(f'Misaligned SigMF recording: {path}')
    mapped = np.memmap(path, mode='r', dtype=dt)
    rows = np.asarray(rows, dtype=np.int64)
    usable = mapped.size // IQ_LEN
    if len(rows) == 0 or rows.min() < 0 or rows.max() >= usable:
        raise ValueError(f'Segment index outside {usable} usable segments: {path}')
    iq = mapped[:usable*IQ_LEN].reshape(usable, IQ_LEN)[rows]
    x = np.stack((iq.real, iq.imag), axis=1).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite I/Q; verify the raw datatype: {path}')
    return x

def subset(root, devices, run, indices, dtype):
    x, y, ix, dev = [], [], [], []
    for c, device in enumerate(devices):
        rows = np.asarray(indices[device], dtype=np.int64)
        x.append(decode(root, device, run, rows, dtype))
        y.append(np.full(len(rows), c, dtype=np.int64))
        ix.append(rows)
        dev.extend([device]*len(rows))
    return dict(x=np.concatenate(x), y=np.concatenate(y), index=np.concatenate(ix),
                device=np.asarray(dev), recording=np.int64(run))

def bounds_fit(x):
    lo, hi = float(np.min(x)), float(np.max(x))
    if not np.isfinite(lo+hi) or hi <= lo:
        raise ValueError('Degenerate training amplitude range')
    return lo, hi

def bounds_apply(x, lo, hi):
    if hi <= lo:
        raise ValueError('Invalid normalization bounds')
    return ((np.asarray(x, dtype=np.float32)-lo)/(hi-lo)).astype(np.float32)

def build(root, out, shot, run, dtype, partition='P1', index_file=None):
    if partition == 'P2' and shot != 5:
        raise ValueError('P2 supports 5-shot only')
    src, tgt = DEVICES[partition]
    inds, provenance = resolve_draw(shot, run, partition, index_file)
    out.mkdir(parents=True, exist_ok=False)
    run_id, start, stop = SOURCE_SPLIT
    sets = {'source': subset(root,src,run_id,{d:range(start,stop) for d in src},dtype)}
    for key, (run_id,start,stop) in TARGET_SPLITS.items():
        if key=='val' and partition=='P2':
            continue  # No P2 validation pool specified in the TeX.
        sets[key] = subset(root,tgt,run_id,{d:range(start,stop) for d in tgt},dtype)
    pool = sets['pool']
    take = np.concatenate([np.flatnonzero(pool['device']==d)[inds[d]] for d in tgt])
    sets['support'] = {k: (v[take] if v.ndim else v) for k,v in pool.items()}
    for key, arrays in sets.items():
        np.savez(out / (key+'.npz'), **arrays)
    (out/'support_indices.json').write_text(json.dumps({'partition':partition,'shot':shot,'run':run,
        'seed':SEEDS[shot][run],'provenance':provenance,'indices':inds},indent=2), encoding='utf-8')

def pack_signal_inputs(real_path, generated_path, out, generated_space):
    """Use support-fitted min-max coordinates for both waveform batches."""
    with np.load(real_path,allow_pickle=False) as real:
        rx, ry = real['x'], real['y']
    with np.load(generated_path,allow_pickle=False) as generated:
        if {'x','y'} <= set(generated.files):
            gx, gy = generated['x'], generated['y']
        elif set(generated.files) == {str(c) for c in range(len(TARGET))}:
            parts=[generated[str(c)] for c in range(len(TARGET))]
            gx=np.concatenate(parts)
            gy=np.repeat(np.arange(len(parts)),[len(z) for z in parts])
        else:
            raise ValueError('Generated NPZ must contain x/y or keys 0..5')
    lo, hi = bounds_fit(rx)
    if generated_space == 'raw':
        gx=bounds_apply(gx,lo,hi)
    elif generated_space != 'support-minmax':
        raise ValueError('Unknown generated coordinate system')
    with out.open('xb') as f:
        np.savez(f, real_iq=bounds_apply(rx,lo,hi), real_labels=ry.astype(np.int64),
                 generated_iq=gx, generated_labels=gy.astype(np.int64))

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('indices'); q.add_argument('--out',type=Path)
    q.add_argument('--partition',choices=DEVICES,default='P1')
    q=sub.add_parser('signal-inputs')
    q.add_argument('--support',type=Path,required=True); q.add_argument('--generated',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True)
    q.add_argument('--generated-space',choices=('raw','support-minmax'),required=True)
    q=sub.add_parser('prepare'); q.add_argument('--raw-root',type=Path,required=True)
    q.add_argument('--out',type=Path,required=True); q.add_argument('--shot',type=int,choices=SHOTS,required=True)
    q.add_argument('--run',type=int,choices=range(RUNS),required=True)
    q.add_argument('--dtype',choices=['auto',*TYPES],default='auto')
    q.add_argument('--partition',choices=DEVICES,default='P1')
    q.add_argument('--index-file', type=Path, help='Optional saved support-index JSON')
    a=p.parse_args()
    if a.action=='indices':
        content=json.dumps(manifest(a.partition),indent=2)
        if a.out:
            with a.out.open('x',encoding='utf-8') as f:
                f.write(content+'\n')
        else:
            print(content)
    elif a.action=='signal-inputs':
        pack_signal_inputs(a.support,a.generated,a.out,a.generated_space)
    else:
        build(a.raw_root,a.out,a.shot,a.run,a.dtype,a.partition,a.index_file)

if __name__=='__main__':
    main()

