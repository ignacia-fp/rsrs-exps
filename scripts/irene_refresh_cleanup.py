#!/usr/bin/env python3
"""Relocate reproducible Cargo trees to scratch, preserving their original paths.

Run inside a batch allocation after previous builds/experiments have finished.
Only the explicitly named vendor/build trees are candidates; scientific data,
source repositories and installed runtime libraries are never selected.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid


def inventory(path):
    files = total = 0
    runtime = {}; links = {}
    for directory, _, names in os.walk(path, followlinks=False):
        for name in names:
            item = Path(directory) / name
            if item.is_symlink():
                links[str(item.relative_to(path))] = os.readlink(item)
                continue
            stat = item.stat()
            files += 1; total += stat.st_size
            if name.endswith('.so') or ('examples' in item.parts and stat.st_mode & 0o111):
                h = hashlib.sha256()
                with item.open('rb') as f:
                    for block in iter(lambda: f.read(2**20), b''): h.update(block)
                runtime[str(item.relative_to(path))] = h.hexdigest()
    return dict(files=files, bytes=total, runtime_sha256=runtime, symlinks=links)


def relocate(previous, scratch, *, apply=False):
    previous = Path(previous).resolve(); scratch = Path(scratch).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ('vendor', 'build'):
        source = previous / name; destination = scratch / name
        if source.is_symlink():
            records.append(dict(source=str(source), status='already_linked', target=str(source.resolve())))
            continue
        if not source.is_dir():
            records.append(dict(source=str(source), status='absent')); continue
        if name == 'build' and not (source / 'release').is_dir():
            raise ValueError('refusing to relocate an unrecognized build tree')
        if name == 'vendor' and not next(source.glob('*/.cargo-checksum.json'), None):
            raise ValueError('refusing to relocate an unrecognized vendor tree')
        before = inventory(source)
        record = dict(source=str(source), destination=str(destination), before=before, status='audited')
        records.append(record)
        print(json.dumps(record), flush=True)
        if not apply: continue
        if destination.exists():
            raise ValueError('destination already exists; inspect it before retrying: '+str(destination))
        temporary = destination.with_name(destination.name+'.incomplete-'+uuid.uuid4().hex)
        shutil.copytree(source, temporary, symlinks=True)
        if inventory(temporary) != before:
            raise ValueError('copied tree differs; original tree has not been changed')
        temporary.rename(destination)
        backup = source.with_name(source.name+'.relocated-'+uuid.uuid4().hex)
        source.rename(backup)
        try: source.symlink_to(destination, target_is_directory=True)
        except BaseException:
            backup.rename(source)
            raise
        record['status'] = 'linked_backup_pending_removal'
        (scratch/'relocation.json').write_text(json.dumps(records, indent=2)+'\n')
        # Verify file counts, sizes and runtime hashes before deleting the
        # duplicate. Installed libraries and scientific data are not moved.
        # The original public path now resolves to the verified scratch copy.
        shutil.rmtree(backup)
        record['status'] = 'relocated_and_verified'
        (scratch/'relocation.json').write_text(json.dumps(records, indent=2)+'\n')
        print(json.dumps(record), flush=True)
    (scratch/'audit.json').write_text(json.dumps(records, indent=2)+'\n')
    return records


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('previous',type=Path); p.add_argument('scratch',type=Path)
    p.add_argument('--apply',action='store_true')
    args=p.parse_args(); relocate(args.previous,args.scratch,apply=args.apply)
