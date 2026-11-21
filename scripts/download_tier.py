"""下载一个发布档位，核对 SHA-256，然后解压到 deploy。仅使用 Python 标准库。"""
import argparse
import hashlib
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tier', choices=['low', 'medium', 'high'], default='high')
args = parser.parse_args()
name = f'sentiment_deploy_{args.tier}.zip'
manifest = dict(line.split('  ', 1)[::-1] for line in (ROOT/'RELEASE_SHA256SUMS').read_text().splitlines())
expected = manifest[name]
downloads = ROOT/'downloads'; downloads.mkdir(exist_ok=True)
archive = downloads/name
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()
if not archive.exists() or sha(archive) != expected:
    url = f'https://github.com/Charlie0768/MDS5020-Group-Project/releases/download/v1.0.0/{name}'
    temporary = archive.with_suffix('.zip.part')
    print('下载', url, flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as out:
        while chunk := response.read(1024*1024):out.write(chunk)
    if sha(temporary) != expected:raise RuntimeError('下载文件哈希不符，停止解压')
    temporary.replace(archive)
destination = ROOT/'deploy'; destination.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as zipped:
    for info in zipped.infolist():
        path = Path(info.filename)
        if path.is_absolute() or '..' in path.parts:raise RuntimeError('不安全的 ZIP 路径')
        existing = destination/path
        if existing.is_file() and existing.read_bytes() != zipped.read(info):
            raise RuntimeError(f'{existing} 已存在且内容不同；请先备份自己的修改')
    assert zipped.testzip() is None
    zipped.extractall(destination)
print('已核对 SHA-256，部署目录：', destination/f'sentiment_{args.tier}')
