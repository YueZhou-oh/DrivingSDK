"""Download wheels, prepare mx_driving releases, and publish with Twine."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from email import policy
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
import zipfile

import requests
from packaging.utils import parse_wheel_filename
from packaging.version import Version


REPOSITORIES = {
    'testpypi': ('https://test.pypi.org', 'https://test.pypi.org/legacy/'),
    'pypi': ('https://pypi.org', 'https://upload.pypi.org/legacy/'),
}
VARIANTS = {
    'torch21a2': ('mx_driving', 1, 'torch>=2.1.0,<2.6.0', 'Atlas A2 / PyTorch 2.1.x'),
    'torch271a2': ('mx_driving', 2, 'torch>=2.6.0,<2.9.0', 'Atlas A2 / PyTorch 2.6-2.8'),
    'torch271a5': ('mx_driving_a5', 2, 'torch>=2.6.0,<2.9.0', 'Ascend 950PR & 950DT Series / PyTorch 2.6-2.8'),
}
RELEASE_README_FILES = {
    'torch21a2': 'README_torch_2.1.0_AtlasA2.md',
    'torch271a2': 'README_torch_2.7.1_AtlasA2.md',
    'torch271a5': 'README_torch_2.7.1_Ascend950.md',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def wheel_filename(url):
    parsed = urlsplit(url)
    require(
        parsed.scheme == 'https' and parsed.hostname and not parsed.username, '下载地址必须为 HTTPS 且不能内嵌账号凭据'
    )
    name = PurePosixPath(parsed.path).name
    require(re.fullmatch(r'[A-Za-z0-9_.+-]+\.whl', name), '下载地址须以 wheel 文件名结尾')
    parse_wheel_filename(name)
    return name


def variant_for(url):
    parts = urlsplit(url).path.lower().split('/')
    if 'torch2.1.0' in parts and 'a5' not in parts and '950' not in parts:
        return 'torch21a2'
    if 'torch2.7.1' in parts:
        return 'torch271a5' if 'a5' in parts or '950' in parts else 'torch271a2'
    raise ValueError('无法从链接判断变体，请用 --variant-url 显式指定')


def output_name(filename, variant, version):
    if variant is None:
        require(
            not any(tag.platform.startswith('linux_') for tag in parse_wheel_filename(filename)[3]),
            f'{filename} 使用 linux_* 标签；mx_driving 日构建包请指定 --version',
        )
        return filename
    project, post, _, _ = VARIANTS[variant]
    source_project, _, build, _ = parse_wheel_filename(filename)
    require(source_project == 'mx-driving' and not build, f'不支持的源 wheel：{filename}')
    py, abi, platform = filename[:-4].split('-')[-3:]
    require(platform in ('linux_aarch64', 'linux_x86_64'), f'不支持的源平台：{platform}')
    return f'{project}-{version}.post{post}-{py}-{abi}-manylinux2014_{platform[6:]}.whl'


def record_row(name, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode('ascii')
    return name, f'sha256={digest}', len(data)


def wheel_entries(archive, filename):
    members = [entry for entry in archive.infolist() if not entry.is_dir()]
    names = {entry.filename for entry in members}
    require(len(names) == len(members), f'{filename} 含重复的 ZIP 条目')
    project, version, *_ = filename.split('-')
    info = f'{project}-{version}.dist-info/'
    require(
        all(info + name in names for name in ('METADATA', 'WHEEL', 'RECORD')),
        f'{filename} 缺少与文件名对应的 wheel 元数据',
    )
    return members, info


def repack(source, target, filename, variant, readme=None):
    project, version, py, abi, platform = target.name[:-4].split('-')
    _, _, torch_dep, hardware = VARIANTS[variant]
    new_info = f'{project}-{version}.dist-info/'
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as wheel:
        members, old_info = wheel_entries(original, filename)
        metadata = BytesParser(policy=policy.default).parsebytes(original.read(old_info + 'METADATA'))
        for header in ('Name', 'Version', 'Summary', 'Description', 'Description-Content-Type', 'Dynamic'):
            del metadata[header]
        metadata['Name'] = project
        metadata['Version'] = version
        metadata['Summary'] = f'mx_driving for {hardware}'
        metadata['Description-Content-Type'] = 'text/markdown; charset=UTF-8'
        # Match the release variant even if the build metadata already lists torch.
        dependencies = [
            value
            for value in metadata.get_all('Requires-Dist', [])
            if not re.match(r'^torch(?=\s|[<>=!~;(\[]|$)', value, re.I)
        ]
        del metadata['Requires-Dist']
        for value in dict.fromkeys([*dependencies, torch_dep, 'numpy', 'pyyaml', 'scipy']):
            metadata['Requires-Dist'] = value
        if readme is None:
            readme = (
                f'# mx_driving\n\nmx_driving {version} for {hardware}.\n\n'
                'Install the matching PyTorch and torch-npu builds for your Ascend environment.\n'
            )
        # Core Metadata is UTF-8 with a plain text body, not a MIME message.
        for header in ('MIME-Version', 'Content-Type', 'Content-Transfer-Encoding'):
            del metadata[header]
        metadata.set_payload('')
        metadata_bytes = metadata.as_bytes(policy=policy.default.clone(utf8=True)) + readme.encode('utf-8')
        tags = f'{py}-{abi}-{platform}'
        wheel_bytes = (
            f'Wheel-Version: 1.0\nGenerator: mx-driving-release\nRoot-Is-Purelib: false\nTag: {tags}\n'
        ).encode()
        entries = []

        def write(name, data, mode=None):
            info = zipfile.ZipInfo(name)  # Fixed timestamps for reproducible runs.
            if mode is not None:
                info.external_attr = mode
                info.create_system = 3
            wheel.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
            entries.append(record_row(name, data))

        replaced = {'METADATA', 'WHEEL', 'RECORD', 'RECORD.jws', 'RECORD.p7s'}
        for member in members:
            name = member.filename
            if name.startswith(old_info):
                relative = name[len(old_info) :]
                if relative in replaced:
                    continue
                name = new_info + relative
            write(name, original.read(member), member.external_attr)
        write(new_info + 'METADATA', metadata_bytes)
        write(new_info + 'WHEEL', wheel_bytes)
        record = io.StringIO(newline='')
        csv.writer(record, lineterminator='\n').writerows([*entries, (new_info + 'RECORD', '', '')])
        wheel.writestr(zipfile.ZipInfo(new_info + 'RECORD'), record.getvalue())


def download(item, output, readme=None):
    url, variant, filename, destination = item
    with tempfile.TemporaryDirectory(dir=output) as temp:
        source = Path(temp) / filename
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            require(
                response.ok and urlsplit(response.url).scheme == 'https',
                f'下载失败：{filename}（HTTP {response.status_code} 或不安全的重定向）',
            )
            with source.open('wb') as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
        prepared_dir = Path(temp) / 'prepared'
        prepared_dir.mkdir()
        prepared = prepared_dir / destination
        if variant:
            repack(source, prepared, filename, variant, readme)
        else:
            shutil.move(source, prepared)
        with zipfile.ZipFile(prepared) as wheel:
            wheel_entries(wheel, destination)
            require(wheel.testzip() is None, f'wheel CRC 校验失败：{destination}')
        path = output / destination
        if path.exists():
            require(sha256(path) == sha256(prepared), f'本地已有不同内容：{path}；请换用 --output-dir')
        else:
            prepared.replace(path)
        print(f'已准备 {path.name}', flush=True)
        return path


def run_twine(args, files, env=None):
    subprocess.run([sys.executable, '-m', 'twine', *args, *map(str, files)], env=env, check=True)


def remote_hashes(repository, project, version):
    site, _ = REPOSITORIES[repository]
    response = requests.get(
        f'{site}/pypi/{project}/{version}/json', timeout=(15, 60), params={'verification': time.time_ns()}
    )
    if response.status_code == 404:
        return {}
    response.raise_for_status()
    return {entry['filename']: entry['digests']['sha256'] for entry in response.json()['urls']}


def publish(files, hashes, repository, token):
    groups = {}
    for file in files:
        project, version, *_ = parse_wheel_filename(file.name)
        groups.setdefault((str(project), str(version)), set()).add(file.name)

    def missing():
        remaining = set()
        for (project, version), names in groups.items():
            remote = remote_hashes(repository, project, version)
            for name in names & remote.keys():
                require(hashes[name] == remote[name], f'远端同名文件 SHA256 不同：{name}')
            remaining.update(names - remote.keys())
        return remaining

    pending = missing()
    if pending:
        env = dict(os.environ, TWINE_USERNAME='__token__', TWINE_PASSWORD=token, TWINE_NON_INTERACTIVE='1')
        run_twine(
            ['upload', '--repository-url', REPOSITORIES[repository][1], '--non-interactive', '--disable-progress-bar'],
            [file for file in files if file.name in pending],
            env,
        )
    for delay in (0, 2, 5, 10, 20, 30):
        if delay:
            time.sleep(delay)
        remaining = missing()
        if not remaining:
            break
    require(not remaining, f'上传命令已完成，但远端尚缺 {len(remaining)} 个文件；可用同一清单重试')
    for (project, version), names in groups.items():
        print(f'远端 SHA256 已核验：{REPOSITORIES[repository][0]}/project/{project}/{version}/ ({len(names)} 个)')


def read_markdown(path):
    content = path.read_text(encoding='utf-8-sig')
    require(content.strip(), f'README 内容为空：{path}')
    return content


def read_release_readmes(directory, version, variants):
    expected = f'pypi_release_{version}'
    require(directory.absolute().name == expected, f'--readme-dir 必须指向与 --version 匹配的 {expected} 目录')
    require(directory.is_dir(), f'README 目录不存在：{directory}')
    readmes = {}
    for variant in sorted(variants):
        path = directory / RELEASE_README_FILES[variant]
        if not path.exists():
            legacy_path = directory / f'README_{variant}.md'
            if legacy_path.is_file():
                path = legacy_path
        require(path.is_file(), f'缺少构建变体 {variant} 的 README：{path}')
        readmes[variant] = read_markdown(path)
    return readmes


def prepare(args):
    if args.from_manifest:
        manifest_path = args.from_manifest.resolve()
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        require(isinstance(manifest, dict), '请选择本工具生成的 manifest.json')
        files = []
        for name, digest in manifest.items():
            require(re.fullmatch(r'[A-Za-z0-9_.+-]+\.whl', name), '清单中存在非法文件名')
            parse_wheel_filename(name)
            file = manifest_path.parent / name
            require(sha256(file) == digest, f'本地清单 SHA256 不匹配：{name}')
            files.append(file)
        require(files, '清单没有 wheel')
        return files, manifest

    urls = args.url.copy()
    for path in args.url_file:
        urls.extend(
            line.strip()
            for line in path.read_text(encoding='utf-8-sig').splitlines()
            if '://' in line.strip() and not line.lstrip().startswith('#')
        )
    version = Version(args.version) if args.version else None
    require(
        not version or (version.post is None and not version.local and not version.epoch and version.dev is None),
        '--version 必须为基础版本，例如 26.2.0 或 26.2.0rc1',
    )
    require(version or not args.variant_url, '--variant-url 需要配合 --version')
    items = [(url, variant_for(url) if version else None) for url in urls]
    for variant, url in args.variant_url:
        require(variant in VARIANTS, f'未知变体：{variant}')
        items.append((url, variant))
    items = list(dict.fromkeys(items))
    require(items, '请用 --url、--url-file 或 --variant-url 提供下载地址')
    jobs = []
    for url, variant in items:
        name = wheel_filename(url)
        destination = output_name(name, variant, version)
        parse_wheel_filename(destination)
        jobs.append((url, variant, name, destination))
    require(len({job[-1] for job in jobs}) == len(jobs), '多条链接生成同名 wheel，请检查构建变体')
    default_readme = read_markdown(args.readme) if args.readme else None
    variant_readmes = (
        read_release_readmes(args.readme_dir, version, {variant for _, variant in items}) if args.readme_dir else {}
    )
    for variant, path in args.variant_readme:
        require(variant in VARIANTS, f'未知 README 变体：{variant}')
        require(variant not in variant_readmes, f'重复指定变体 README：{variant}')
        variant_readmes[variant] = read_markdown(Path(path))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(lambda item: download(item, output, variant_readmes.get(item[1], default_readme)), jobs))
    return files, {file.name: sha256(file) for file in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', action='append', default=[], help='HTTPS wheel URL (repeatable)')
    parser.add_argument('--url-file', action='append', type=Path, default=[], help='UTF-8 URL list (repeatable)')
    parser.add_argument(
        '--variant-url',
        action='append',
        nargs=2,
        metavar=('VARIANT', 'URL'),
        default=[],
        help='Explicit variant: ' + ', '.join(VARIANTS),
    )
    parser.add_argument('--version', help='Base release version; enable mx_driving wheel repacking')
    parser.add_argument(
        '--readme-dir',
        type=Path,
        metavar='DIR',
        help='Read variant descriptions from pypi_release_<version>/README_torch_<version>_<platform>.md',
    )
    parser.add_argument('--readme', type=Path, help='UTF-8 Markdown description for all repacked variants')
    parser.add_argument(
        '--variant-readme',
        action='append',
        nargs=2,
        metavar=('VARIANT', 'FILE'),
        default=[],
        help='Override --readme for a variant (repeatable): ' + ', '.join(VARIANTS),
    )
    parser.add_argument('--output-dir', type=Path, default=Path('dist/wheel-release'))
    parser.add_argument('--from-manifest', type=Path, help='Reuse already prepared and hashed wheels')
    parser.add_argument('--repository', choices=['testpypi', 'pypi-test', 'pypi'])
    parser.add_argument('--dry-run', action='store_true', help='Download and check without uploading')
    credentials = parser.add_mutually_exclusive_group()
    credentials.add_argument('--token', help='PyPI API token; prefer --token-file or --token-env')
    credentials.add_argument('--token-file', type=Path, help='Read API token from a local file')
    credentials.add_argument('--token-env', help='Name of environment variable holding API token')
    args = parser.parse_args()
    if (args.readme_dir or args.readme or args.variant_readme) and (not args.version or args.from_manifest):
        parser.error('README options require --version and cannot be used with --from-manifest')
    if args.readme_dir and (args.readme or args.variant_readme):
        parser.error('--readme-dir cannot be combined with --readme or --variant-readme')
    if args.from_manifest and (args.url or args.url_file or args.variant_url or args.version):
        parser.error('--from-manifest cannot be combined with download options')
    if not args.dry_run and not args.repository:
        parser.error('--repository is required unless --dry-run is set')
    try:
        token = None
        if not args.dry_run:
            if args.token_file:
                token = args.token_file.read_text(encoding='utf-8-sig').strip()
            else:
                token = args.token or os.environ.get(args.token_env or 'TWINE_PASSWORD', '')
            require(
                token.startswith('pypi-') and not any(char.isspace() for char in token),
                '请通过 --token、--token-file 或 --token-env 提供目标仓库的 API 令牌',
            )
        files, hashes = prepare(args)
        run_twine(['check', '--strict'], files)
        if not args.from_manifest:
            manifest = files[0].parent / 'manifest.json'
            manifest.write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf-8')
            print(f'SHA256 清单：{manifest}', flush=True)
        if not args.dry_run:
            publish(files, hashes, 'testpypi' if args.repository == 'pypi-test' else args.repository, token)
    except requests.RequestException:
        parser.exit(1, '网络请求失败（下载 URL 与凭据未显示）。\n')
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
