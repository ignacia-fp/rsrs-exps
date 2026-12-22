#!/usr/bin/env python3
"""Run the unchanged 36 anchors, full-cache screens and repeat the two winners."""
import copy
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from prepare_irene_refresh import prepare_sweep,read,write


def records(root):
    result=[]
    for path in (root/'sweep/results').glob('*/*/input-case.json'):
        out=path.parent
        if not (out/'factor-validation.json').is_file():continue
        case=read(path);r=read(out/'rsrs_report.json');n=r['rsrs'];validation=read(out/'factor-validation.json')
        row=dict(case=str(path),strategy=out.parent.name,repetition=out.name,
            group=read(out/'benchmark-meta.json')['group'],eligible=validation['comparison_eligible'],
            factor_seconds=r['timings_seconds']['factorization'],
            native_seconds=n['total_seconds'],native_peak_bytes=n['peak_resident_memory_bytes'],
            factor_bytes=n.get('factor_memory',{}).get('total_bytes'),
            level_rows=[(v['level'],v['maximum_sample_rows_used'],v['active_dofs_after']) for v in n['levels']],
            validation=validation['relative_action_differences'])
        result.append(row)
    (root/'sweep/measurements.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def winners(root,rows,minimum_repetitions=1):
    groups={}
    for r in rows:
        if r['group']=='fullcache':
            groups.setdefault(r['strategy'],[]).append(r)
    groups={k:g for k,g in groups.items() if len(g)>=minimum_repetitions
        and all(r['eligible'] and r['native_peak_bytes']<160*2**30 for r in g)}
    if not groups:raise ValueError('no full-cache strategy passed numerical/memory validation')
    keys=sorted(groups,key=lambda k:statistics.median(v['factor_seconds'] for v in groups[k]))
    return [groups[k][0] for k in keys[:2]]


def execute(root,path):
    out=Path(read(path)['output'])
    if (out/'factor-validation.json').is_file():return
    print('[sweep] starting',str(path),flush=True)
    with (out/'live.log').open('a') as log:
        subprocess.run(['ccc_mprun','-n','1','/usr/bin/time','-f',
            '{"wall_seconds":%e,"user_seconds":%U,"system_seconds":%S,"peak_rss_kib":%M}',
            '-o',str(out/'process-time.json'),sys.executable,'-u',
            str(root/'scripts/cached_benchmark_worker.py'),str(path)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
    records(root)


def main():
    root=Path(os.environ['RSRS_REFRESH_ROOT']);previous=Path(os.environ['RSRS_PREVIOUS_ROOT'])
    jobs=prepare_sweep(root,previous)
    for path in jobs:execute(root,path)
    for row in winners(root,records(root)):
        source=read(row['case']);metadata=read(Path(source['output'])/'benchmark-meta.json')
        for rep in (2,3):
            case=copy.deepcopy(source);out=Path(source['output']).with_name('rep-'+str(rep))
            case.update(name=row['strategy']+'-rep-'+str(rep),output=str(out),resume=False)
            metadata['export']=False
            write(out/'benchmark-meta.json',metadata);write(out/'input-case.json',case)
            execute(root,out/'input-case.json')
    rows=records(root);chosen=winners(root,rows,minimum_repetitions=3)[0]
    write(root/'sweep/selected.json',dict(case=chosen['case'],strategy=chosen['strategy'],
        scope='validated full-cache factorisation; median of repeated runs',apply_commit_policy='serial'))
    lines=['# Updated cluster factorisation sweep','','36 original anchors, eight full-cache screens and four winner repeats.',
        'All cases use the standard runner; timings exclude sampling and checkpoint export. Cold sample reads are separately recorded.',
        'Numerical gates compare deterministic actions within each sample policy; full-cache screens are not same-policy comparisons to the anchors.','',
        '| Strategy | Runs | Median factor s | Peak native GiB | Eligible |','|---|---:|---:|---:|---|']
    for key in sorted({r['strategy'] for r in rows}):
        g=[r for r in rows if r['strategy']==key]
        lines.append('| '+key+' | '+str(len(g))+' | '+f"{statistics.median(r['factor_seconds'] for r in g):.3f}"+' | '+f"{max(r['native_peak_bytes'] for r in g)/2**30:.3f}"+' | '+str(all(r['eligible'] for r in g))+' |')
    (root/'sweep/report.md').write_text('\n'.join(lines)+'\n')
    print('[sweep] complete selected',json.dumps(chosen),flush=True)


if __name__=='__main__':main()
