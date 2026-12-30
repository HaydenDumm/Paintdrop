"""Archive a release and optional test model. Never trim the version library automatically."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
MODULES = ('bridge', 'paintdrop', 'profiles', 'sculpt', 'skills', 'tests')
LOOSE = ('.gitignore', 'README.md', 'LICENSE', 'build.py', 'make_chime.py',
         'paintdrop.cmd', 'paintdrop.sh', 'CHARACTER_TOOLS.md', 'version_models.py')
SUFFIX = {'.py','.gd','.toml','.sh','.cmd','.md','.wav','.txt','.json','.png','.npz'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def files(source):
    for item in LOOSE:
        if (source/item).is_file():
            yield source/item
    for name in MODULES:
        for path in sorted((source/name).rglob('*')):
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source):
                continue
            if set(path.relative_to(source).parts)&{'__pycache__','.venv','.git','work','out'}:
                continue
            if path.suffix in SUFFIX or path.name in ('LICENSE','.gitignore','.gitattributes'):
                yield path


def store(source, library, model=None):
    source=source.resolve()
    version=re.search(r'(?m)^version = "([0-9]+\.[0-9]+\.[0-9]+)"',
                      (source/'paintdrop/blender_manifest.toml').read_text()).group(1)
    dest=library.resolve()/version
    if dest.is_relative_to(source):
        raise ValueError('Choose a version library outside the source tree')
    package=source/'dist'/f'paintdrop-{version}.zip'
    if model and (model.suffix.lower()!='.blend' or not model.is_file()):
        raise ValueError('Choose an existing Blender model')
    with ZipFile(package) as z:
        if z.testzip() or f'version = "{version}"' not in z.read('blender_manifest.toml').decode():
            raise ValueError('Rebuild the package before archiving it')
        for path in (source/'paintdrop').glob('*.py'):
            if z.read(path.name).replace(b'\r\n',b'\n')!=path.read_bytes().replace(b'\r\n',b'\n'):
                raise ValueError('Rebuild the package to include '+path.name)
    dest.mkdir(parents=True,exist_ok=True)
    manifest={f.relative_to(source).as_posix():digest(f) for f in files(source)}
    tag=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:12]
    archive=dest/f'source-{version}-{tag}.zip'
    if not archive.exists():
        with ZipFile(archive,'x',compression=ZIP_DEFLATED) as out:
            for name in manifest:
                out.write(source/name,name)
            out.writestr('checksums.json',json.dumps(manifest,indent=2))
    with ZipFile(archive) as z:
        if any(hashlib.sha256(z.read(k)).hexdigest()!=v for k,v in manifest.items()):
            raise ValueError('Archive differs from source')
    print('Verified',archive)
    for src in [package]+([model] if model else []):
        target=dest/src.name
        expected=digest(src)
        if target.exists() and digest(target)!=expected:
            target=dest/(src.stem+'-'+expected[:12]+src.suffix)
        if not target.exists():
            with src.open('rb') as f,target.open('xb') as out:
                shutil.copyfileobj(f,out)
        if digest(target)!=expected:
            raise ValueError('Verify the copy of '+src.name)
        print('Verified',target)
        if src==model:
            # Publish only a complete, verified model. A second build may
            # use a hash suffix so older copies remain accessible on disk.
            with tempfile.NamedTemporaryFile('w',dir=dest,encoding='utf8',delete=False) as record:
                record.write(target.name)
            Path(record.name).replace(dest/'comparison.txt')
    print('Which model versions should we keep? No files have been removed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--model',type=Path)
    args=parser.parse_args()
    store(args.source,args.store,args.model)
