import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from runtime import DATA_ROOT, DB_ROOT, PROJECT, WORK, sha256

ARCHIVE = DATA_ROOT / '_archive_v0.6'
V07_MANIFEST = WORK / 'input_manifest_v0.7.json'


def archive_v06():
    if ARCHIVE.exists():
        manifest = json.loads((ARCHIVE/'archive_manifest.json').read_text())
        if any(not (ARCHIVE/k).is_file() or sha256(ARCHIVE/k)!=v['sha256']
               for k,v in manifest['files'].items()):
            raise RuntimeError('Existing v0.6 archive differs from its saved manifest')
        return manifest
    for db in ('mimic','eicu'):
        meta=json.loads((DATA_ROOT/db/'meta.json').read_text())
        if len(meta['outputs']['action_hourly.parquet']['schema'])!=35:
            raise RuntimeError('A pristine v0.6 output is required for initial archive')
        for name,info in meta['outputs'].items():
            if sha256(DATA_ROOT/db/name)!=info['sha256']:
                raise RuntimeError('Current output does not match v0.6 metadata')
    staging=DATA_ROOT/'_archive_v0.6.pending'
    if staging.exists():
        raise RuntimeError('An unfinished archive exists; inspect it before continuing')
    staging.mkdir()
    files={}
    for db in ('mimic','eicu'):
        shutil.copytree(DATA_ROOT/db,staging/db)
        for original in sorted((DATA_ROOT/db).rglob('*')):
            if not original.is_file():continue
            rel=original.relative_to(DATA_ROOT)
            digest=sha256(original)
            if sha256(staging/rel)!=digest:
                raise RuntimeError('Archive copy verification failed')
            files[str(rel)]={'bytes':original.stat().st_size,'sha256':digest}
    manifest={'version':'v0.6','created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'files':files,'all_copies_verified':True}
    (staging/'archive_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    staging.rename(ARCHIVE)
    return manifest


def input_snapshot():
    protected=[]
    for folder in ('spec','stage-10/audit','stage-10/mappings'):
        protected.extend(p for p in (PROJECT/folder).rglob('*') if p.is_file())
    protected.extend((PROJECT/'stage-10/extraction').glob('00_dictionary_check_*.py'))
    return {
        'source_file_metadata':{str(p.relative_to(DB_ROOT)):{'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
                                for p in DB_ROOT.rglob('*') if p.is_file()},
        'protected_input_hashes':{str(p.relative_to(PROJECT)):sha256(p) for p in sorted(set(protected))},
    }


def ensure_v07_manifest():
    WORK.mkdir(exist_ok=True)
    current=input_snapshot()
    if V07_MANIFEST.exists():
        saved=json.loads(V07_MANIFEST.read_text())
        if saved!=current:
            raise RuntimeError('v0.7 protected input/source snapshot has changed')
    else:
        V07_MANIFEST.write_text(json.dumps(current,ensure_ascii=False,indent=2))
    return current
