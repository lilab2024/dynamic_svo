# Provenance without a git index: HEAD commit, working tree compared blob by blob with HEAD,
# package versions, platform, data checksums (spec section 6; D047).
import datetime
import hashlib
import importlib.metadata
import os
import platform
import subprocess
import sys

IGNORED_DIRS = {'.git', '__pycache__', '.pytest_cache', '.ipynb_checkpoints'}


def _git(code_dir, args):
    r = subprocess.run(['git', '-c', 'safe.directory=*', '-c', 'credential.helper=', '-c', 'color.ui=never'] + list(args),
                       cwd=code_dir, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError('git ' + ' '.join(args) + ' failed: ' + r.stderr.strip())
    return r.stdout


def blob_sha1(path):
    with open(path, 'rb') as fh:
        b = fh.read()
    return hashlib.sha1(('blob ' + str(len(b))).encode('ascii') + bytes([0]) + b).hexdigest()


def working_tree_state(code_dir):
    head = _git(code_dir, ['rev-parse', 'HEAD']).strip()
    tracked = {}
    for ln in _git(code_dir, ['ls-tree', '-r', '--full-tree', 'HEAD']).splitlines():
        meta, path = ln.split(chr(9), 1)
        tracked[path] = meta.split()[2]
    present = set()
    for dp, dn, fn in os.walk(code_dir):
        dn[:] = [d for d in dn if d not in IGNORED_DIRS]
        for f in fn:
            if f.endswith('.pyc') or f == '.git':
                continue
            rel = os.path.relpath(os.path.join(dp, f), code_dir).replace(os.sep, '/')
            present.add(rel)
    modified = sorted(p for p, sha in tracked.items() if p not in present or blob_sha1(os.path.join(code_dir, p)) != sha)
    untracked = sorted(present - set(tracked))
    return {'commit': head, 'clean': not modified and not untracked, 'modified': modified, 'untracked': untracked}


def package_versions(names=('numpy', 'pandas', 'scipy', 'torch')):
    out = {'python': sys.version.split()[0]}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def collect(code_dir, task, settings, data_files=None):
    return {
        'task': task,
        'started_utc': utc_now(),
        'argv': list(sys.argv),
        'git': working_tree_state(code_dir),
        'versions': package_versions(),
        'platform': {'system': platform.system(), 'release': platform.release(), 'machine': platform.machine(),
                     'executable': sys.executable},
        'settings': settings,
        'data_md5': {k: file_md5(p) for k, p in sorted((data_files or {}).items())},
    }
