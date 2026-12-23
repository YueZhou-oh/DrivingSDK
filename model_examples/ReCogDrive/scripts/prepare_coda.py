"""Prepare real CODA training images with ReCogDrive's published QA."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data_dir', type=Path, required=True)
args = parser.parse_args()
DEST = args.data_dir.resolve()
DEST.mkdir(parents=True, exist_ok=True)
SOURCES = {
    'Train-00000-of-00032.parquet': 'https://huggingface.co/datasets/KaiChen1998/coda-lm-llava-format/resolve/68796ba5b7a840bdc253abae4d73c11cab7e67fd/English/Train-00000-of-00032.parquet',
    'recogdrive_coda_lm.original.jsonl': 'https://huggingface.co/datasets/owl10/ReCogDrive_Pretraining/resolve/main/CODA-LM/dataset_coda_lm.jsonl',
}


def download(path, url):
    if path.exists():
        return
    chunk_size = 8 * 1024 * 1024
    response = requests.head(url, allow_redirects=False, timeout=30)
    response.raise_for_status()
    direct_url = response.headers.get('Location', url)
    size = int(response.headers.get('X-Linked-Size') or response.headers['Content-Length'])
    parts = path.parent / (path.name + '.parts')
    parts.mkdir(exist_ok=True)

    def fetch(start):
        session = requests.Session()
        session.trust_env = False
        end = min(size - 1, start + chunk_size - 1)
        part = parts / str(start)
        for attempt in range(10):
            offset = part.stat().st_size if part.exists() else 0
            if offset == end - start + 1:
                return
            if offset > end - start + 1:
                raise RuntimeError(f'Oversized partial download: {part}')
            try:
                with session.get(
                    direct_url, headers={'Range': f'bytes={start + offset}-{end}'}, stream=True, timeout=(20, 60)
                ) as response:
                    response.raise_for_status()
                    expected = f'bytes {start + offset}-{end}/{size}'
                    if response.status_code != 206 or response.headers.get('Content-Range') != expected:
                        raise RuntimeError(f'Range response mismatch: {response.status_code} {response.headers}')
                    with part.open('ab') as stream:
                        for chunk in response.iter_content(128 * 1024):
                            stream.write(chunk)
            except requests.RequestException as error:
                print(f'Range {start} attempt {attempt}: {error}', flush=True)
                continue
        if part.stat().st_size != end - start + 1:
            raise RuntimeError(f'Could not complete {part}')

    starts = list(range(0, size, chunk_size))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, _ in enumerate(pool.map(fetch, starts), 1):
            print(f'{path.name}: {index}/{len(starts)} blocks', flush=True)
    with path.with_suffix(path.suffix + '.partial').open('wb') as stream:
        for start in starts:
            with (parts / str(start)).open('rb') as part:
                while chunk := part.read(8 * 1024 * 1024):
                    stream.write(chunk)
    assert path.with_suffix(path.suffix + '.partial').stat().st_size == size
    path.with_suffix(path.suffix + '.partial').rename(path)
    print(f'downloaded {path.name}: {size} bytes', flush=True)


for filename, source_url in SOURCES.items():
    download(DEST / filename, source_url)

qa_sha = hashlib.sha256((DEST / 'recogdrive_coda_lm.original.jsonl').read_bytes()).hexdigest()
assert qa_sha == 'a518895a64ae6e896f8756daaa550144f5e4123d15a67f1bb55c9e0321918c20'
expected_sha = '016293a4d17b77141d2114e1d3c6a204c112d245e668747cef38904b122b9252'
actual_sha = hashlib.sha256((DEST / 'Train-00000-of-00032.parquet').read_bytes()).hexdigest()
assert actual_sha == expected_sha, (actual_sha, expected_sha)
parquet = pq.ParquetFile(DEST / 'Train-00000-of-00032.parquet')
print(parquet.schema, flush=True)
# HF stores PIL images without their original filenames. Recover the official
# converter's sorted JSON order, then verify EVERY general-answer string against
# the source annotation before assigning its image filename.
annotation_revision = 'cd15548c553b1369b4d95d5c3e5cb4fee2b230d2'
index_path = DEST / 'original_train_index.json'
if not index_path.exists():
    index_response = requests.get(
        'https://huggingface.co/api/datasets/KaiChen1998/coda-lm/tree/'
        + annotation_revision
        + '/CODA-LM/Train?limit=1000',
        timeout=30,
    )
    index_response.raise_for_status()
    index_path.write_text(json.dumps(index_response.json(), indent=2))
annotation_index = sorted(
    (item for item in json.loads(index_path.read_text()) if item['path'].endswith('.json')),
    key=lambda item: item['path'],
)
annotations_dir = DEST / 'source_annotations'
annotations_dir.mkdir(exist_ok=True)


def get_annotation(item):
    local = annotations_dir / Path(item['path']).name
    for attempt in range(5):
        if local.exists():
            raw = local.read_bytes()
        else:
            try:
                result = requests.get(
                    'https://huggingface.co/datasets/KaiChen1998/coda-lm/resolve/'
                    + annotation_revision
                    + '/'
                    + item['path'],
                    timeout=30,
                )
                result.raise_for_status()
                raw = result.content
            except requests.RequestException:
                if attempt == 4:
                    raise
                continue
        # Match the Git blob object ID; SHA-1 is required by the source format.
        blob_hash = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw, usedforsecurity=False).hexdigest()
        assert blob_hash == item['oid'], (item['path'], blob_hash, item['oid'])
        local.write_bytes(raw)
        return json.loads(raw)


rows = []
for batch in parquet.iter_batches(batch_size=64):
    rows.extend(batch.to_pylist())
indices = [int(row['id'].removeprefix('Train_general_')) for row in rows]
assert all(row['id'].startswith('Train_general_') for row in rows)
assert max(indices) < len(annotation_index)
with ThreadPoolExecutor(max_workers=16) as annotation_pool:
    source_annotations = list(annotation_pool.map(get_annotation, [annotation_index[i] for i in indices]))
images = {}
for row, idx, annotation in zip(rows, indices, source_annotations):
    answer = annotation['general_perception']['description and explanation']
    assert row['conversations'][1]['value'] == answer, (row['id'], annotation_index[idx]['path'])
    identifier = Path(annotation_index[idx]['path']).stem.removeprefix('val_')
    target = DEST / 'images' / (identifier + '.jpg')
    target.parent.mkdir(exist_ok=True)
    Image.open(io.BytesIO(row['image']['bytes'])).verify()
    target.write_bytes(row['image']['bytes'])
    images[identifier] = str(target.relative_to(DEST))
print(f'Verified all {len(rows)} image identities against official annotations', flush=True)
print(f'Image identifiers: {list(images)[:8]}', flush=True)
records = []
for line in (DEST / 'recogdrive_coda_lm.original.jsonl').open():
    row = json.loads(line)
    image = row.get('image', '')
    if isinstance(image, str) and Path(image).stem in images:
        row['image'] = images[Path(image).stem]
        records.append(row)
if len(records) < 160:
    raise RuntimeError(f'Insufficient matching genuine ReCogDrive QA: {len(records)}')
with (DEST / 'train.jsonl').open('w') as output_stream:
    for row in records:
        output_stream.write(json.dumps(row, ensure_ascii=False) + '\n')
meta = {
    'CODA-LM': {
        'root': str(DEST),
        'annotation': str(DEST / 'train.jsonl'),
        'data_augment': False,
        'repeat_time': 1,
        'length': len(records),
    }
}
(DEST / 'meta.json').write_text(json.dumps(meta, indent=2))
manifest = {
    'sources': SOURCES,
    'qa_records': len(records),
    'images': len(set(images.values())),
    'image_identity_validation': {
        'annotation_repo': 'KaiChen1998/coda-lm',
        'revision': annotation_revision,
        'exact_answer_matches': len(rows),
    },
    'sha256': {name: hashlib.sha256((DEST / name).read_bytes()).hexdigest() for name in SOURCES},
}
(DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2), flush=True)
