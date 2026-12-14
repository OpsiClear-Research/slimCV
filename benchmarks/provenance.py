"""Portable source fingerprints for the current benchmark report set."""
import hashlib
from pathlib import Path

SCHEMA='cpp-python-build-posix-lf-v2'


def source_fingerprint(root, *, package='slimcv'):
    root=Path(root)
    files=[root/'CMakeLists.txt',root/'pyproject.toml']
    for path in files:
        if not path.is_file():raise FileNotFoundError(path)
    cmake_dir=root/'cmake'
    if cmake_dir.is_dir():
        files+=sorted(cmake_dir.glob('*.cmake'))
    files+=list((root/'src').glob('*'))+list((root/'include'/package).glob('*'))
    files+=list((root/'python'/package).glob('*.py'))
    digest=hashlib.sha256()
    for path in sorted((p for p in files if p.is_file()),key=lambda p:p.relative_to(root).as_posix()):
        name=path.relative_to(root).as_posix().encode('utf-8')
        data=path.read_bytes().replace(b'\r\n',b'\n')
        for value in (name,data):
            digest.update(len(value).to_bytes(8,'little'));digest.update(value)
    return {'source_sha256':digest.hexdigest(),'source_hash_schema':SCHEMA,
            'source_hash_scope':f'CMakeLists.txt, cmake/*.cmake, pyproject.toml, src/*, include/{package}/*, python/{package}/*.py'}
