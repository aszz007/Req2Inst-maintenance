
"""Audit recovered assets and prepare B3-Shared-v1 source-group manifests."""

import collections
import csv
import importlib.util
import io
import json
import re
import unicodedata
import zipfile
from contextlib import redirect_stdout
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from exp10_weighted_output import build_prompts, digest, file_digest, read_json, write_json

DOMAINS = ('text', 'image', 'uml')
PARTITIONS = ('ExpertTrain', 'RoutingDev', 'FinalTest')


def normalized(value):
    value = unicodedata.normalize('NFC', value.replace('\r\n', '\n').replace('\r', '\n')).strip()
    try:
        obj = json.loads(value)
    except ValueError:
        return value
    if isinstance(obj, (dict, list)):
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return value


def prompt_for(row):
    return build_prompts({'one': [dict(id=row['row_id'], domain=row['domain'], input=row['input'])]})[row['row_id']]


def group_rows(rows):
    parents = {row['row_id']: row['row_id'] for row in rows}
    if len(parents) != len(rows):
        raise ValueError('Duplicate row ID')
    edges, first = [], {}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for row in sorted(rows, key=lambda item: item['row_id']):
        key = row['row_id']
        row['input_sha256'] = digest(row['input'])
        row['canonical_input_sha256'] = digest(normalized(row['input']))
        row['prompt_sha256'] = digest(prompt_for(row))
        signatures = row.get('source_keys', []) + [
            ['input', row['canonical_input_sha256']], ['prompt', row['prompt_sha256']]]
        row['strong_keys'] = signatures
        for kind, value in signatures:
            earlier = first.setdefault((kind, value), key)
            if earlier != key:
                parents[root(key)] = root(earlier)
                edges.append(dict(left=earlier, right=key, reason=kind, value=value))
    members = collections.defaultdict(list)
    for key in parents:
        members[root(key)].append(key)
    group_ids = {key: digest(sorted(value)) for key, value in members.items()}
    for row in rows:
        row['group_id'] = group_ids[root(row['row_id'])]
    return edges


def assign(rows, names, ratios, seed=42):
    totals = collections.Counter(row['domain'] for row in rows)
    if set(totals) != set(DOMAINS):
        raise ValueError('Missing domain in split input')
    groups = collections.defaultdict(collections.Counter)
    for row in rows:
        groups[row['group_id']][row['domain']] += 1
    order = sorted(groups, key=lambda g: (-groups[g].total(), digest_seed(seed, g)))
    counts = {n: collections.Counter() for n in names}
    targets = dict(zip(names, map(Fraction, ratios), strict=True))
    mapping = {}
    for group in order:
        sizes = groups[group]

        def change(name):
            return sum((Fraction(sizes[d] ** 2 + 2 * counts[name][d] * sizes[d], totals[d] ** 2)
                        - 2 * targets[name] * Fraction(sizes[d], totals[d])) for d in DOMAINS)

        name = min(names, key=change)
        counts[name].update(sizes)
        mapping[group] = name
    return mapping


def digest_seed(seed, group):
    from hashlib import sha256
    return sha256(f'{seed}|{group}'.encode()).hexdigest()


def validate_folds(rows, folds):
    members = [{r['group_id'] for r in rows if folds.get(r['group_id']) == f}
               for f in sorted(set(folds.values()))]
    if (len(members) < 3 or set(folds) != {r['group_id'] for r in rows}
            or any(a & b for a, b in combinations(members, 2))
            or any({r['domain'] for r in rows if r['group_id'] in g} != set(DOMAINS) for g in members)):
        raise ValueError('RoutingDev requires at least three source-disjoint folds containing all domains')


def partition(rows, directory, ratios=('0.8', '0.1', '0.1')):
    edges = group_rows(rows)
    mapping = assign(rows, PARTITIONS, ratios)
    separated = {name: sorted((r for r in rows if mapping[r['group_id']] == name),
                              key=lambda r: r['row_id']) for name in PARTITIONS}
    report = {}
    occupied = {}
    for name, items in separated.items():
        report[name] = {}
        for domain in DOMAINS:
            subset = [r for r in items if r['domain'] == domain]
            counts = collections.Counter(r['group_id'] for r in subset)
            report[name][domain] = dict(rows=len(subset), groups=len(counts),
                                        unique_inputs=len({r['canonical_input_sha256'] for r in subset}),
                                        largest_group=max(counts.values(), default=0),
                                        proportion=len(subset) / sum(r['domain'] == domain for r in rows),
                                        target=float(ratios[PARTITIONS.index(name)]))
        for row in items:
            for kind, value in row['strong_keys']:
                if occupied.setdefault((kind, value), name) != name:
                    raise ValueError('Mandatory group key crosses partitions')
        inputs = [{k: r[k] for k in ('row_id', 'group_id', 'domain', 'input', 'input_sha256',
                                    'canonical_input_sha256', 'prompt_sha256')} for r in items]
        refs = [dict(row_id=r['row_id'], input_sha256=r['input_sha256'], reference=r['reference'])
                for r in items]
        for filename, content in [('Inputs.json', inputs), ('References.json', refs)]:
            write_json(directory / name / filename, content)

    dev = separated['RoutingDev']
    k = min(5, *(report['RoutingDev'][d]['groups'] for d in DOMAINS))
    folds = {}
    issue = None
    try:
        if k < 3 or any(not item[d]['rows'] for item in report.values() for d in DOMAINS):
            raise ValueError('Missing domain in split or fewer than three RoutingDev groups in a domain')
        folds = assign(dev, tuple(range(k)), [Fraction(1, k)] * k)
        validate_folds(dev, folds)
    except ValueError as exc:
        issue = str(exc)
    write_json(directory / 'Folds.json', dict(k=k, groups=folds, blocker=issue))
    write_json(directory / 'Groups.json', dict(mapping=mapping, edges=edges))
    write_json(directory / 'Partitions.json', report)
    return separated, report, issue


def load_source_audit(maintenance):
    path = maintenance / 'outputs/RevisionPrep/SourceAudit/r2c4_source_overlap.py'
    spec = importlib.util.spec_from_file_location('source_audit', path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    from src.training import data_loader
    audit.loader = data_loader
    return audit, data_loader


def historical(maintenance, audit, loader, directory):
    import numpy as np
    from rouge_score.rouge_scorer import RougeScorer

    text_loader, image_loader, uml_loader = (
        loader.TextDatasetLoader(), loader.ImageDatasetLoader(), loader.UMLDatasetLoader())
    text_loader.dataset_dir = maintenance / 'data/dataset/text'
    image_loader.dataset_csv = maintenance / 'data/dataset/image/image_dataset.csv'
    uml_loader.dataset_csv = maintenance / 'data/dataset/uml/uml_dataset.csv'
    datasets = dict(text=text_loader.load_csv_files(), image=image_loader.load_csv_file(),
                    uml=uml_loader.load_csv_file())
    for domain, rows in datasets.items():
        for row in rows:
            row['domain'] = domain
    datasets['general'] = [r for rows in datasets.values() for r in rows]
    splits = {k: loader.split_dataset_for_expert(v, k) for k, v in datasets.items()}
    cache = maintenance / 'outputs/inference_cache'
    scorer = RougeScorer(['rougeL'], use_stemmer=True)
    router_train = set()
    results = {}
    for domain, (_, _, test) in splits.items():
        audit_item = audit.check_cache(test, f'lora_moe/{domain}_predictions.json')
        if not audit_item['ordered_inputs_match']:
            raise ValueError(f'Historical cache order mismatch: {domain}')
        cols = {domain: cache / f'lora_moe/{domain}_predictions.json'}
        if domain == 'general':
            cols['text'] = cache / 'exp3_moe3_general_via_text/general_via_text_predictions.json'
        else:
            for name in DOMAINS:
                if name != domain:
                    cols[name] = cache / f'exp3_cross_domain/{name}_expert_on_{domain}_predictions.json'
        columns = {e: read_json(p)['samples'] for e, p in cols.items()}
        if any([r['input'] for r in test] != [r['input'] for r in column] for column in columns.values()):
            raise ValueError(f'Historical cross-domain cache order mismatch: {domain}')
        order = [e for e in (*DOMAINS, 'general') if e in columns]
        rebuilt = [(*DOMAINS, 'general').index(max(order, key=lambda e: scorer.score(
            row['output'], columns[e][i]['prediction'])['rougeL'].fmeasure))
                   for i, row in enumerate(test)]
        feature_path = cache / f'exp10_router_features/{domain}_hidden_states.npz'
        with np.load(feature_path) as saved:
            labels = saved['labels'].tolist()
        n_train = int(len(test) * .4) if domain == 'general' else len(test) - int(len(test) * .2)
        router_train.update(normalized(r['input']) for r in test[:n_train])
        mismatches = [i for i, (a, b) in enumerate(zip(rebuilt, labels, strict=True)) if a != b]
        results[domain] = dict(cache=audit_item, feature_sha256=file_digest(feature_path), compared=order,
                               missing=sorted(set((*DOMAINS, 'general')) - set(order)),
                               mismatch_indices=mismatches, pool=dict(collections.Counter(labels)),
                               train=dict(collections.Counter(labels[:n_train])), n_train=n_train,
                               inputs_by_domain_and_train_label=dict(collections.Counter(
                                   f"{r['domain']}:{label}" for r, label in zip(test[:n_train], labels[:n_train]))))
    overlap = {}
    general_train = {normalized(r['input']) for r in splits['general'][0]}
    all_train = general_train | {normalized(r['input']) for d in DOMAINS for r in splits[d][0]}
    for d in DOMAINS:
        train = {normalized(r['input']) for r in splits[d][0]}
        rows = [r for r in splits['general'][2] if r['domain'] == d]
        overlap[d] = dict(forward=sum(normalized(r['input']) in general_train for r in splits[d][2]),
                          forward_total=len(splits[d][2]), reverse=sum(normalized(r['input']) in train for r in rows),
                          reverse_total=len(rows),
                          outside_all_train=sum(normalized(r['input']) not in all_train for r in datasets[d]))
    weights = maintenance / 'checkpoints/exp10_learned_router/router_mlp_best.pt'
    original = maintenance / 'outputs/router_mlp_recovery/original_baseline'
    log = original / 'stdout.log'
    lines = [line for line in log.read_text(encoding='utf8').splitlines()
             if 'cache not found' in line.lower() or 'Training set' in line]
    write_json(directory / 'Historical.json',
               dict(labels=results, overlaps=overlap, router=file_digest(weights),
                    original_router=file_digest(original / 'artifacts/router_mlp_best.pt'),
                    log_sha256=file_digest(log), log_evidence=lines,
                    scope='Reconstructed partitions. Historical expert training membership is unverified.'))
    return datasets, router_train, all_train


def text_bundle(audit, bundle, directory):
    from hashlib import sha256

    versions, rows, conflicts = {}, [], []
    with zipfile.ZipFile(bundle) as z:
        if z.testzip():
            raise ValueError('Text ZIP CRC failure')
        entries = sorted(n for n in z.namelist() if n.endswith('.csv'))
        if {Path(n).stem for n in entries} != set(audit.RAW_NAMES) or len(entries) != 6:
            raise ValueError('Expected six named Text tables')
        for name in entries:
            project = Path(name).stem
            raw = z.read(name)
            entries = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
            originals = audit.load_csv(audit.DATA / 'raw/text/Original_Data' / f'{audit.RAW_NAMES[project]}.csv')
            final = audit.load_csv(audit.DATA / 'dataset/text' / f'{project}_dataset.csv')
            enhanced = audit.load_csv(audit.DATA / 'raw/text/enhanced_Data' / f'enhanced_{project}.csv', False)
            pair_fields = ('High_Requirements', 'Low_Requirements')
            fields = (*pair_fields, 'Instruction')
            pair = lambda entry: tuple(normalized(entry[key]) for key in pair_fields)
            triple = lambda entry: tuple(normalized(entry[key]) for key in fields)
            before, after = collections.Counter(map(triple, final)), collections.Counter(map(triple, entries))
            source_by_bag = collections.defaultdict(set)
            high_to_ids = collections.defaultdict(set)
            input_to_ids = collections.defaultdict(set)
            for i, item in enumerate(originals, 1):
                source_by_bag[audit.bags(item['high_text'], item['low_text'])].add(
                    (normalized(item['high_text']), normalized(item['low_text']), i))
            enhanced_pairs = collections.Counter(tuple(normalized(x) for x in line[:2]) for line in enhanced)
            roles = set()
            for entry in entries:
                local_id = entry['id'].strip()
                sid = entry['source_id'].strip()
                if not (sid and local_id) or local_id in roles:
                    raise ValueError(f'Missing source or duplicate row ID in {name}')
                roles.add(local_id)
                h, low = pair(entry)
                rid = f'text:{project}:{local_id}'
                high_to_ids[h].add(sid)
                input_to_ids[low].add(sid)
                matches = source_by_bag.get(audit.bags(h, low), set())
                pairs = {(oh, ol) for oh, ol, _ in matches}
                source_keys = [['source', sid]]
                if (h, low) in pairs:
                    source_keys.append(['original-pair', digest([project, h, low])])
                elif len(pairs) == 1 and len(audit.tokens(low)) >= 8:
                    oh, ol = next(iter(pairs))
                    if enhanced_pairs[h, low]:
                        source_keys.append(['original-pair', digest([project, oh, ol])])
                    conflicts.append(dict(row_id=rid, kind='word-order-candidate', originals=sorted(matches),
                                          enhanced_pair_present=bool(enhanced_pairs[h, low])))
                elif not matches or len(pairs) > 1:
                    conflicts.append(dict(row_id=rid, kind='unverified-original-parent', originals=sorted(matches)))
                rows.append(dict(row_id=rid, domain='text', input=low, raw=entry,
                                 reference=entry['Instruction'], source_keys=source_keys,
                                 source_id=sid, variant=local_id))
            versions[project] = dict(rows=len(entries), sha256=sha256(raw).hexdigest(), encoding='utf-8-sig',
                                     triple_matches=(before & after).total(), added=(after - before).total(),
                                     removed=(before - after).total(), original_rows=len(originals),
                                     enhanced_rows=len(enhanced),
                                     added_records=[dict(fields=list(k), count=n) for k, n in sorted((after-before).items())],
                                     removed_records=[dict(fields=list(k), count=n) for k, n in sorted((before-after).items())],
                                     high_multiple_source_ids=[sorted(ids) for ids in high_to_ids.values() if len(ids)>1],
                                     input_multiple_source_ids=[sorted(ids) for ids in input_to_ids.values() if len(ids)>1])
    write_json(directory / 'TextVersions.json', dict(zip_sha256=file_digest(bundle), tables=versions,
                                                      unresolved=conflicts, source_files=audit.INPUT_HASHES))
    return rows


def candidate(maintenance, directory, bundle, draft, assets):
    import sys
    from PIL import Image

    csv.field_size_limit(10_000_000)
    audit, loader = load_source_audit(maintenance)
    with redirect_stdout(sys.stderr):
        old, router_train, expert_train = historical(maintenance, audit, loader, directory)
    rows = text_bundle(audit, bundle, directory)
    audit.visual_sources(old['image'], old['uml'])
    for domain in ('image', 'uml'):
        csv_path = maintenance / f'data/dataset/{domain}/{domain}_dataset.csv'
        originals = audit.load_csv(csv_path)
        for i, (row, original) in enumerate(zip(old[domain], originals, strict=True)):
            key = str(row['asset_id'])
            relative = (f'data/raw/image/coco_1k/{key}.jpg' if domain == 'image'
                        else f'data/raw/uml/plant_uml_all/{key}.png')
            source = None
            signatures = [['asset-id', f"{'coco' if domain == 'image' else 'plantuml'}:{key}"],
                          ['asset-sha256', row['asset_hash']]]
            if domain == 'uml':
                with Image.open(maintenance / relative) as picture:
                    source = picture.info['plantuml']
                signatures.extend([['diagram-sha256', digest(normalized(source))], ['uml-family', row['family']]])
            rows.append(dict(row_id=f'{domain}:{key}', domain=domain, input=row['input'], raw=original,
                             reference=original['Instruction'], source_keys=signatures, asset_path=relative,
                             asset_sha256=row['asset_hash'], diagram_source=source,
                             diagram_sha256=row.get('diagram_source'),
                             family=row.get('family'), variant=i))
    exposures = collections.defaultdict(set)
    for path in sorted((maintenance / 'outputs/RevisionPrep/WeightedOutput').rglob('Manifest.json')):
        if 'SharedV1' in path.parts:
            continue
        manifest = read_json(path)
        for item in manifest.get('rows', []) if isinstance(manifest, dict) else []:
            if isinstance(item.get('input'), str):
                exposures[normalized(item['input'])].add(path.parent.name)
    splits, stats, issue = partition(rows, directory / 'Candidate')
    group_seen = {r['group_id'] for r in rows if normalized(r['input']) in exposures}
    outside = {}
    for name, members in splits.items():
        outside[name] = [dict(row_id=r['row_id'], domain=r['domain'], group_id=r['group_id'],
                              prior_diagnostics=sorted(exposures[normalized(r['input'])]),
                              prior_group=r['group_id'] in group_seen,
                              reconstructed_router_train=normalized(r['input']) in router_train,
                              reconstructed_expert_train=normalized(r['input']) in expert_train)
                         for r in members]
    # The draft assigns source counts, with no additional edges. Use audited source IDs
    # where available and visual asset IDs as a labeled proxy for its standalone comparison.
    spec = importlib.util.spec_from_file_location('author_split_draft', draft)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    draft_rows = {d: [{'source_id': r.get('source_id') or r['row_id']} for r in rows if r['domain'] == d]
                  for d in DOMAINS}
    draft_map = author.build_source_split_map(draft_rows)
    differences = collections.Counter((r['domain'], name, draft_map[r.get('source_id') or r['row_id']])
                                      for name, members in splits.items() for r in members)
    domain_partitions = collections.defaultdict(set)
    for name, members in splits.items():
        for r in members:
            if r.get('family'):
                domain_partitions[re.sub(r'_[^_]+$', '', r['family'])].add(name)
    keys = ('row_id', 'domain', 'group_id', 'input_sha256', 'canonical_input_sha256', 'prompt_sha256')
    write_json(directory / 'Candidate/Manifest.json',
               dict(status='provisional', rows=[{k: r[k] for k in keys} |
                    dict(partition=name, reference_sha256=digest(r['reference']))
                    for name, members in splits.items() for r in members]))
    write_json(directory / 'Candidate/Lineage.json', rows)
    write_json(directory / 'Exposure.json', outside)
    write_json(directory / 'Sources.json', dict(
        data_files=audit.INPUT_HASHES, author_draft_sha256=file_digest(draft),
        draft_proxy_matrix=[dict(domain=d, partition=p, draft=q, count=n)
                            for (d, p, q), n in sorted(differences.items())],
        uml_domain_only={k: sorted(v) for k, v in sorted(domain_partitions.items())},
        source_scripts={p.name: file_digest(p) for p in assets},
        activity_candidates=[str(p.relative_to(maintenance)) for p in
                             sorted((maintenance / 'data').rglob('*')) if p.is_file() and
                             re.search(r'activity|plantuml_flowcharts', p.as_posix(), re.I)],
        scope='Provisional. Source mappings, activity replacement and historical exposure require review.',
        fold_blocker=issue))
    print(json.dumps(stats, indent=2))
