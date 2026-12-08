"""Build, verify, extract, and launch the B3-Shared-v1 AutoDL handoff."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SOURCE_SHA = 'df8bec609ab2e77083ba03ecf464137cd8b4ed6610e6708638f942fea636d465'
MANIFEST_SHA = 'e81cd841ba86a5d61dff8c4527798c5b5da308454a1538dc133d431ac8185180'
FOLD_SHA = 'c8f550f23ed682332e38b3939ea988b548679a25d25c46c0c10301066cdc8983'
EXTRAS = (
    'requirements-b3-autodl.txt', 'docs/b3-autodl.md', 'tests/test_b3_autodl.py',
    'scripts/evaluation/experiments/b3_autodl.py',
    'scripts/evaluation/experiments/shared_checkpoint.py',
    'scripts/evaluation/experiments/shared_probe.py',
    'scripts/evaluation/experiments/shared_perf.py',
)
CHANGED = {
    'scripts/evaluation/experiments/exp10_shared_v1.py',
    'scripts/evaluation/experiments/shared_models.py',
}
TINY_FILES = ('config.json', 'generation_config.json', 'model.safetensors', 'special_tokens_map.json',
              'tokenizer_config.json', 'tokenizer.json')
TINY_ADAPTERS = tuple(f'Adapters/{expert}_expert/{name}'
                      for expert in ('text', 'image', 'uml', 'general')
                      for name in ('adapter_config.json', 'adapter_model.safetensors'))
DATA_PACKS = {
    'TrainDev': ('Manifest.json', 'Folds.json', 'ExpertTrain/Inputs.json', 'ExpertTrain/References.json',
                 'RoutingDev/Inputs.json'),
    'DevReferences': ('RoutingDev/References.json',),
    'TestInputs': ('FinalTest/Inputs.json',),
}
STAGES = ('fixture', 'preflight', 'probe', 'train', 'columns', 'route', 'predict-dev', 'score-dev',
          'predict-test', 'score-test')


def describe(stream):
    checksum = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
        checksum.update(block)
        size += len(block)
    return dict(sha256=checksum.hexdigest(), bytes=size)


def identity(path):
    with path.open('rb') as stream:
        return describe(stream)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, indent=2, sort_keys=True)
        stream.write('\n')


def checked_paths(paths):
    folded = set()
    for name in paths:
        value = PurePosixPath(name)
        if (value.is_absolute() or '..' in value.parts or value.as_posix() != name
                or '\\' in name or ':' in name or not value.parts or name.casefold() in folded):
            raise ValueError(f'Invalid or case-colliding package path: {name}')
        folded.add(name.casefold())


def zip_package(dest, name, source_dir, files, normalize=False):
    path = dest / f'{name}.zip'
    checked_paths(files)
    members = {}
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as archive:
        for relative in sorted(files):
            data = (source_dir / relative).read_bytes()
            if normalize:
                data = data.replace(b'\r\n', b'\n')
            archive.writestr(relative, data)
            members[relative] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    return dict(path=path.name, files=members, **identity(path))


def prepare(args):
    handoff = args.local / 'ServerHandoff'
    candidate = args.local / 'Data/Candidate'
    for path, sha in ((handoff / 'Source.zip', SOURCE_SHA), (candidate / 'Manifest.json', MANIFEST_SHA),
                      (candidate / 'Folds.json', FOLD_SHA)):
        if identity(path)['sha256'] != sha:
            raise ValueError(f'Local01 digest changed: {path}')
    old_files = read_json(handoff / 'Files.json')['files']
    with ZipFile(handoff / 'Source.zip') as archive:
        if set(archive.namelist()) != set(old_files):
            raise ValueError('Local01 Source.zip and Files.json disagree')
        for name, expected in old_files.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise ValueError(f'Local01 archived file digest mismatch: {name}')
            if name not in CHANGED and identity(ROOT / name)['sha256'] != expected:
                raise ValueError(f'Unexpected change since Local01: {name}')
    args.out.mkdir(parents=True, exist_ok=False)
    bootstrap = args.out / 'b3_autodl.py'
    bootstrap.write_bytes(Path(__file__).read_bytes().replace(b'\r\n', b'\n'))
    packages = {'Source': zip_package(args.out, 'Source', ROOT, sorted(set(old_files) | set(EXTRAS)), True),
                'TinyQwen3': zip_package(args.out, 'TinyQwen3', args.tiny,
                                         [f'TinyQwen3/{name}' for name in TINY_FILES] + list(TINY_ADAPTERS))}
    for name, files in DATA_PACKS.items():
        packages[name] = zip_package(args.out, name, candidate, files)
    base_dir = args.out / 'Qwen3-8B'
    base_dir.mkdir()
    expected_base = read_json(handoff / 'Preflight.json')['base']
    base_files = {}
    for name in sorted((*expected_base, 'LICENSE', 'README.md')):
        print(f'Staging base {name}', flush=True)
        shutil.copyfile(args.base / name, base_dir / name)
        entry = identity(base_dir / name)
        if name in expected_base and entry['sha256'] != expected_base[name]:
            raise ValueError(f'Base digest mismatch: {name}')
        base_files[name] = entry
    packages['Qwen3-8B'] = dict(path=base_dir.name, files=base_files,
                               bytes=sum(item['bytes'] for item in base_files.values()))
    write_json(args.out / 'Transfer.json', dict(
        packages=packages, manifest_sha256=MANIFEST_SHA, folds_sha256=FOLD_SHA,
        bootstrap=identity(bootstrap),
        provenance='Local01 provisional data. Upload and formal use depend on author authorization.',
        local_only_test_reference=identity(candidate / 'FinalTest/References.json'),
    ))


def verify(entry, root, into=None):
    checked_paths([entry['path']])
    path = root / entry['path']
    files = entry['files']
    checked_paths(files)
    if 'sha256' not in entry:
        if not path.is_dir() or {p.name for p in path.iterdir()} != set(files):
            raise ValueError(f'Unexpected base directory contents: {path}')
        for name, expected in files.items():
            if identity(path / name) != expected:
                raise ValueError(f'Bad base file: {name}')
        if into is not None:
            raise ValueError('Use the verified Qwen3-8B directory directly')
        return
    if identity(path) != {key: entry[key] for key in ('sha256', 'bytes')}:
        raise ValueError(f'Archive integrity mismatch: {path.name}')
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError(f'Invalid archive members: {path.name}')
        for name, expected in files.items():
            with archive.open(name) as stream:
                if describe(stream) != expected:
                    raise ValueError(f'Member integrity mismatch: {name}')
        if into is None:
            return
        target = into.resolve()
        for name in files:
            member = target / name
            if not member.resolve().is_relative_to(target) or member.exists():
                raise ValueError(f'Extraction would overwrite or escape its directory: {member}')
        for name in files:
            member = target / name
            member.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as src, member.open('xb') as dst:
                shutil.copyfileobj(src, dst)


def check_environment(cuda, storage):
    import torch
    from shared_checkpoint import training_environment
    from exp10_shared_v1 import ROOT as imported_root
    import src.training.data_loader

    if imported_root != ROOT or not Path(src.training.data_loader.__file__).resolve().is_relative_to(ROOT):
        raise RuntimeError('B3 imports resolved outside the handoff source')
    if cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError('Native CUDA BF16 is unavailable')
    packages = {line.split('==')[0]: importlib.metadata.version(line.split('==')[0])
                for line in (ROOT / 'requirements-b3-autodl.txt').read_text().splitlines() if '==' in line
                and not line.startswith('#') and not line.startswith('torch==')}
    package_pins = dict(line.split('==') for line in (ROOT / 'requirements-b3-autodl.txt').read_text().splitlines()
                        if line and not line.startswith('#'))
    packages['torch'] = str(torch.__version__)
    differences = {name: [package_pins[name], version] for name, version in packages.items()
                   if version.split('+')[0] != package_pins[name]}
    report = dict(root=str(ROOT), os=platform.platform(), runtime=training_environment('cuda' if cuda else 'cpu'),
                  packages=packages, version_differences=differences,
                  storage=str(storage.resolve()), storage_free=shutil.disk_usage(storage).free)
    if cuda:
        report['gpu_memory'] = torch.cuda.get_device_properties(0).total_memory
        report['nvidia_smi'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv'], text=True).strip()
    print(json.dumps(report, indent=2))
    if differences or not sys.version_info[:2] == (3, 12) or (cuda and torch.version.cuda != '12.8'):
        raise RuntimeError('Resolve runtime version differences before deployment')


def launch(args):
    if args.stage == 'probe' and args.smoke:
        raise ValueError('The resource probe requires the BF16 base and approved probe data')
    program = 'shared_probe.py' if args.stage == 'probe' else 'exp10_shared_v1.py'
    command = [sys.executable, '-u', str(HERE / program)]
    if args.stage != 'probe':
        command.append(args.stage)
    command += ['--work', str(args.work.resolve()), '--dataset', str(args.dataset.resolve())]
    for name in ('base', 'approval', 'bert_model', 'facts'):
        value = getattr(args, name)
        if value is not None:
            command.extend(['--' + name.replace('_', '-'), str(value.resolve())])
    if args.stage == 'train':
        command += ['--checkpoint-every', str(args.checkpoint_every), '--micro-batch', str(args.micro_batch)]
        if args.short_domain_micro_batch is not None:
            command.extend(['--short-domain-micro-batch', str(args.short_domain_micro_batch)])
        if args.answer_logits_only:
            command.append('--answer-logits-only')
    if args.stage != 'probe' and not args.smoke:
        command += ['--mode', 'server']
    env = os.environ | dict(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUTF8='1')
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare')
    for option in ('local', 'out', 'base', 'tiny'):
        build.add_argument(f'--{option}', type=Path, required=True)
    check = commands.add_parser('verify')
    check.add_argument('--transfer', type=Path, required=True)
    check.add_argument('package', nargs='+')
    check.add_argument('--into', type=Path)
    env = commands.add_parser('environment')
    env.add_argument('--storage', type=Path, required=True)
    env.add_argument('--cuda', action='store_true')
    run = commands.add_parser('run')
    run.add_argument('stage', choices=STAGES)
    for name in ('work', 'dataset', 'base', 'approval', 'bert-model', 'facts'):
        run.add_argument(f'--{name}', type=Path, required=name in ('work', 'dataset'))
    run.add_argument('--smoke', action='store_true')
    run.add_argument('--checkpoint-every', type=int, default=25)
    run.add_argument('--micro-batch', type=int, default=1)
    run.add_argument('--short-domain-micro-batch', type=int)
    run.add_argument('--answer-logits-only', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
    elif args.command == 'verify':
        packages = read_json(args.transfer)['packages']
        if args.into is not None and len(args.package) != 1:
            parser.error('Extract one package at a time')
        for name in args.package:
            verify(packages[name], args.transfer.parent, args.into)
            print(f'Verified {name}', flush=True)
    elif args.command == 'environment':
        check_environment(args.cuda, args.storage)
    else:
        return launch(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
