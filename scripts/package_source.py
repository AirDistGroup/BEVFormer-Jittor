"""Create and verify a GitHub-ready source archive without weights or caches."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = {'bevformer_jtorch', 'docs', 'examples', 'migration', 'scripts', 'checkpoints'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'BEVFormer-Jittor.zip')
    args = parser.parse_args()
    files = []
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if '__pycache__' in rel.parts or path.suffix in {'.pyc', '.so', '.pth', '.pt', '.npz'}:
            continue
        if len(rel.parts) > 1 and rel.parts[0] not in DIRECTORIES:
            continue
        if len(rel.parts) == 1 and path.suffix not in {'.md', '.py', '.sh', '.txt'} and path.name not in {'.gitignore', '.gitattributes'}:
            continue
        files.append(path)
    manifest = {p.relative_to(ROOT).as_posix(): {
        'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()
    } for p in files}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, 'BEVFormer-Jittor/' + path.relative_to(ROOT).as_posix())
        archive.writestr('BEVFormer-Jittor/PACKAGE_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
        for name, entry in manifest.items():
            assert hashlib.sha256(archive.read('BEVFormer-Jittor/' + name)).hexdigest() == entry['sha256']
    print(json.dumps({'archive': str(args.output.resolve()), 'files': len(files),
                      'bytes': args.output.stat().st_size,
                      'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
