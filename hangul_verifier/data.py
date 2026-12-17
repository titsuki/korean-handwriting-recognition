"""Auditable, deterministic source indexing and image-disjoint pair datasets."""
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .hangul import InputError, decompose, normalize_expected
from .images import decode_image, resize_image

SPLITS=('train','validation','test')
CATEGORIES=('positive','near_negative','normal_negative','blank_negative')


class DataError(ValueError):
    pass


class QualityError(DataError):
    """Valid inputs cannot satisfy required acceptance counts/quality."""


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def digest_value(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def read_jsonl(path):
    with Path(path).open() as stream:
        for n,line in enumerate(stream,1):
            if line.strip():
                try:yield json.loads(line)
                except json.JSONDecodeError as error:raise DataError(f'Invalid JSONL at line {n}') from error


def read_hgu1(path):
    with Path(path).open('rb') as stream:
        if stream.read(8)!=b'HGU1    ':raise DataError(f'Invalid HGU1 magic: {path}')
        index=0
        while True:
            offset=stream.tell();header=stream.read(6)
            if not header:break
            if len(header)!=6:raise DataError(f'Truncated HGU1 header: {path}:{index}')
            w,h,image_type=header[2:5]
            if not w or not h or image_type!=0:raise DataError(f'Invalid dimensions/type: {path}:{index}')
            pixels=stream.read(w*h)
            if len(pixels)!=w*h:raise DataError(f'Truncated HGU1 pixels: {path}:{index}')
            try:label=header[:2].decode('euc-kr')
            except UnicodeDecodeError as error:raise DataError(f'Invalid HGU1 label: {path}:{index}') from error
            yield {'label':label,'pixels':np.frombuffer(pixels,np.uint8).reshape(h,w),
                   'record_index':index,'offset':offset,'width':w,'height':h}
            index+=1


def _record(image,label,path,source_sha,record_index,requested,kind='handwritten',writer=None,origin=None,generation=None,offset=None):
    pixels=resize_image(image)
    raw=image.convert('L')
    original=hashlib.sha256(raw.width.to_bytes(4,'little')+raw.height.to_bytes(4,'little')+raw.tobytes()).hexdigest()
    normalized=hashlib.sha256(pixels.tobytes()).hexdigest()
    image_id=digest_value([source_sha,record_index,original])
    return {'image_id':image_id,'source_ref':{'path':str(Path(path).resolve()),'file_sha256':source_sha,
             'kind':'hgu1' if str(path).lower().endswith('.hgu1') else 'image','record_index':record_index,'offset':offset},
            'content_sha256':original,'normalized_sha256':normalized,'label':label,'width':image.width,
            'height':image.height,'kind':kind,'writer_id':writer,'origin_id':origin,'generation':generation,
            'requested_split':requested,'_pixels':pixels}


def _store_pixels(record,store):
    pixels=record.pop('_pixels')
    if store is not None:
        record['_pixel_offset']=store.tell()
        store.write(pixels.tobytes())
    return record


def index_sources(train_dirs,test_dirs,provenance=None,image_manifest=None,pixel_store=None):
    """Stream decoded pixels; retain only provenance and content hashes in RAM."""
    train_dirs=[Path(p).resolve() for p in train_dirs];test_dirs=[Path(p).resolve() for p in test_dirs]
    files=[]
    for requested,dirs in [('pool',train_dirs),('test',test_dirs)]:
        for folder in dirs:
            if not folder.is_dir():raise DataError(f'Source directory not found: {folder}')
            found=sorted(folder.rglob('*.hgu1'))
            if not found:raise DataError(f'No HGU1 files: {folder}')
            files.extend((requested,p) for p in found)
    if not files:raise DataError('No source files')
    if len({str(p) for _,p in files})!=len(files):raise DataError('Source file occurs in multiple inputs')
    source_root=Path(os.path.commonpath([str(p) for p in train_dirs+test_dirs]))
    prov={}
    if provenance:
        for r in read_jsonl(provenance):
            path=Path(r['source_path'])
            if not path.is_absolute():path=source_root/path
            key=(str(path.resolve()),r.get('record_index'))
            if key in prov:raise DataError('Duplicate provenance record')
            prov[key]=r
    records=[];non_hangul=0
    def remember(record):records.append(_store_pixels(record,pixel_store))
    for requested,path in files:
        sha=file_digest(path)
        for row in read_hgu1(path):
            try:label=normalize_expected(row['label'])
            except InputError:non_hangul+=1;continue
            info=prov.get((str(path),row['record_index']),prov.get((str(path),None),{}))
            remember(_record(Image.fromarray(row['pixels']),label,path,sha,row['record_index'],requested,
                            writer=info.get('writer_id'),origin=info.get('origin_id'),offset=row['offset']))
    if image_manifest:
        base=Path(image_manifest).resolve().parent
        for n,row in enumerate(read_jsonl(image_manifest)):
            path=(base/row['source_path']).resolve()
            kind=row.get('kind','handwritten');split=row['split']
            if kind not in ('handwritten','synthetic','blank') or split not in SPLITS:
                raise DataError('Invalid image manifest kind/split')
            if kind=='synthetic' and split!='train':raise DataError('Synthetic characters are train-only')
            label=None if kind=='blank' else normalize_expected(row['label'])
            if kind=='blank' and row.get('label') is not None:raise DataError('Blank must not have a label')
            if kind=='synthetic' and (not row.get('origin_id') or not row.get('generation')):
                raise DataError('Synthetic image requires provenance')
            image=decode_image(path.read_bytes())
            remember(_record(image,label,path,file_digest(path),n,split,kind,row.get('writer_id'),
                                   row.get('origin_id'),row.get('generation')))
    grouped=defaultdict(list)
    for record in records:grouped[record['normalized_sha256']].append(record)
    conflicts=[{'normalized_sha256':h,'expected_labels':sorted({r['label'] for r in group if r['label'] is not None}),
                'images':[{'source':r['source_ref'],'label':r['label']} for r in group]}
               for h,group in grouped.items() if len({r['label'] for r in group})>1]
    return records,{'source_images':len(records),'non_hangul_skipped':non_hangul,'conflicts':conflicts}


def _exclude(records,path,audit):
    rules={}
    if path:
        for rule in read_jsonl(path):
            h=rule.get('normalized_sha256');labels=rule.get('expected_labels')
            if not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h):
                raise DataError('Invalid exclusion hash')
            if not isinstance(labels,list) or not labels or len(set(labels))!=len(labels):
                raise DataError('Invalid expected_labels in exclusion')
            if any(normalize_expected(c)!=c for c in labels):raise DataError('Noncanonical exclusion label')
            if not all(isinstance(rule.get(k),str) and rule[k].strip() for k in ['reason','evidence']):
                raise DataError('Exclusion needs reason/evidence')
            if h in rules:raise DataError('Duplicate exclusion hash')
            rules[h]=rule
    groups=defaultdict(list)
    for record in records:groups[record['normalized_sha256']].append(record)
    for h,rule in rules.items():
        if h not in groups or set(rule['expected_labels'])!={r['label'] for r in groups[h]}:
            raise DataError('Exclusion label/hash does not match source evidence')
    unresolved=[c for c in audit['conflicts'] if c['normalized_sha256'] not in rules]
    if unresolved:raise DataError(f'Conflicting labels: {len(unresolved)} groups; explicit exclusions required')
    removed=[r for r in records if r['normalized_sha256'] in rules]
    audit['excluded_images']=len(removed)
    audit['exclusions']=[{**rules[h],'count':len(groups[h]),'sources':[r['source_ref'] for r in groups[h]]}
                         for h in sorted(rules)]
    return [r for r in records if r['normalized_sha256'] not in rules]


def _assign_splits(records,fraction,seed):
    if not 0<fraction<1:raise DataError('validation fraction must be between zero and one')
    parent=list(range(len(records)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    keys={}
    for i,r in enumerate(records):
        for field in ['normalized_sha256','content_sha256','writer_id','origin_id']:
            if r.get(field) is not None:
                key=(field,r[field])
                if key in keys:union(i,keys[key])
                else:keys[key]=i
    groups=defaultdict(list)
    for i in range(len(records)):groups[find(i)].append(records[i])
    pools=[]
    for group in groups.values():
        fixed={r['requested_split'] for r in group}-{'pool'}
        if ('test' in fixed and (fixed!={'test'} or any(r['requested_split']=='pool' for r in group))) or len(fixed)>1:
            raise DataError('Cross-split overlap in content/writer/origin group')
        group_id=digest_value(sorted(r['image_id'] for r in group))
        for r in group:r['group_id']=group_id
        if fixed:
            for r in group:r['split']=next(iter(fixed))
        else:pools.append((digest_value([seed,group_id]),group))
    pools.sort(key=lambda x:x[0]);target=sum(len(g) for _,g in pools)*fraction
    val_count=0
    for _,group in pools:
        split='validation' if val_count<target else 'train'
        if split=='validation':val_count+=len(group)
        for r in group:r['split']=split
    if not all(any(r['split']==s for r in records) for s in SPLITS):raise DataError('Insufficient independent groups for splits')


def _supported(records,audit):
    labels={s:{r['label'] for r in records if r['split']==s and r['kind']=='handwritten'} for s in SPLITS}
    candidates=set.intersection(*labels.values())
    initial=set(candidates)
    while candidates:
        chars=sorted(candidates);parts=np.array([decompose(c) for c in chars]);dist=(parts[:,None]!=parts[None,:]).sum(-1)
        keep={c for i,c in enumerate(chars) if np.any(dist[i]==1) and np.any(dist[i]>=2)}
        if keep==candidates:break
        candidates=keep
    if not candidates:raise DataError('No supported characters with both negative categories')
    all_labels={r['label'] for r in records if r['label'] is not None}
    audit['excluded_characters']={c:('missing_real_split' if c not in initial else 'missing_negative_candidates')
                                  for c in sorted(all_labels-candidates)}
    return sorted(candidates)


def _add_blanks(records,out,seed,pixel_store):
    if any(r['kind']=='blank' for r in records):return
    ntrain=max(64,min(4096,sum(r['split']=='train' for r in records)//100))
    folder=out/'blank_sources';folder.mkdir()
    seen={r['normalized_sha256'] for r in records}
    for index,split in enumerate(SPLITS):
        rng=np.random.default_rng(seed+10000+index)
        for i in range(ntrain if split=='train' else 100):
            pixels=rng.integers(248,256,(64,64),dtype=np.uint8)
            if split=='test' and i==0:pixels.fill(255)
            path=folder/f'{split}-{i:05d}.png';Image.fromarray(pixels).save(path)
            r=_record(Image.fromarray(pixels),None,path,file_digest(path),0,split,'blank',
                      origin=f'blank-v1:{seed}:{split}:{i}',generation={'algorithm':'white-noise-v1','seed':seed+10000+index,'index':i})
            if r['normalized_sha256'] in seen:raise DataError('Generated blank overlaps another source')
            seen.add(r['normalized_sha256']);r['split']=split;r['group_id']=r['image_id'];records.append(_store_pixels(r,pixel_store))


def _pairs(records,chars,seed,split):
    components=np.array([decompose(c) for c in chars]);distance=(components[:,None]!=components[None,:]).sum(-1)
    indices={c:i for i,c in enumerate(chars)};by_label=defaultdict(list)
    pairs=[];seen=set();incoming=Counter()
    rng=np.random.default_rng(seed+SPLITS.index(split))
    def add(r,expected,category):
        key=(r['image_id'],expected)
        if key in seen:return
        seen.add(key);axis=None
        if category=='near_negative':axis=['cho','jung','jong'][int(np.flatnonzero(components[indices[r['label']]]!=components[indices[expected]])[0])]
        pair={'pair_id':digest_value([r['image_id'],expected,'pairs-v1']),'image_id':r['image_id'],
              'split':split,'expected_char':expected,'expected_parts':list(decompose(expected)),
              'target':int(category=='positive'),'category':category,'near_axis':axis}
        pairs.append(pair);incoming[(category,expected)]+=1
    for r in records:
        if r['split']!=split or not r['eligible']:continue
        if r['kind']=='blank':
            for j in (range(len(chars)) if split!='train' else rng.choice(len(chars),min(3,len(chars)),replace=False)):
                add(r,chars[int(j)],'blank_negative')
            continue
        c=r['label'];by_label[c].append(r);i=indices[c]
        add(r,c,'positive')
        near=np.flatnonzero(distance[i]==1);normal=np.flatnonzero(distance[i]>=2)
        add(r,chars[int(rng.choice(near))],'near_negative')
        add(r,chars[int(rng.choice(normal))],'normal_negative')
    for expected in chars:
        i=indices[expected]
        for category,mask in [('near_negative',distance[i]==1),('normal_negative',distance[i]>=2)]:
            if not incoming[(category,expected)]:
                candidate=next((r for j in np.flatnonzero(mask) for r in by_label[chars[int(j)]]),None)
                if candidate is None:raise DataError('Cannot cover negative expectation')
                add(candidate,expected,category)
    return pairs


def source_summary(records,characters):
    """Auditable counts from labels/provenance only, without model predictions."""
    real=[r for r in records if r['kind']=='handwritten']
    eligible=[r for r in records if r['eligible'] and r['label'] is not None]
    parts={c:decompose(c) for c in characters}
    counts={split:Counter(r['label'] for r in eligible if r['split']==split) for split in SPLITS}
    kind_counts=Counter((r['split'],r['label'],r['kind']) for r in eligible)
    by_char={}
    for char in characters:
        distance={c:sum(a!=b for a,b in zip(parts[char],parts[c])) for c in characters}
        near=[c for c in characters if distance[c]==1];normal=[c for c in characters if distance[c]>=2]
        by_char[char]={'near_candidate_characters':len(near),'normal_candidate_characters':len(normal),
            'splits':{split:{'handwritten_positive_images':kind_counts[(split,char,'handwritten')],
                             'synthetic_positive_images':kind_counts[(split,char,'synthetic')],
                             'near_candidate_images':sum(counts[split][c] for c in near),
                             'normal_candidate_images':sum(counts[split][c] for c in normal)} for split in SPLITS}}
    groups=defaultdict(set)
    for r in records:groups[r['group_id']].add(r['split'])
    unknown=sum(r['writer_id'] is None for r in real)
    return {'writer_count':len({r['writer_id'] for r in real}) if real and unknown==0 else None,
            'known_writer_count':len({r['writer_id'] for r in real if r['writer_id'] is not None}),
            'unknown_writer_images':unknown,'synthetic_image_count':sum(r['kind']=='synthetic' for r in eligible),
            'synthetic_image_fraction':sum(r['kind']=='synthetic' for r in eligible)/len(eligible) if eligible else None,
            'cross_split_group_overlap_count':sum(len(v)>1 for v in groups.values()),'by_character':by_char}


def prepare_dataset(train_dirs,test_dirs,out,validation_fraction=.1,seed=42,provenance=None,
                    image_manifest=None,exclusions=None,min_pairs=1000):
    with tempfile.TemporaryFile(prefix='hangul-pixels-') as pixel_store:
        return _prepare_dataset(train_dirs,test_dirs,out,validation_fraction,seed,provenance,
                                image_manifest,exclusions,min_pairs,pixel_store)


def _prepare_dataset(train_dirs,test_dirs,out,validation_fraction=.1,seed=42,provenance=None,
                    image_manifest=None,exclusions=None,min_pairs=1000,pixel_store=None):
    out=Path(out).resolve()
    if out.exists():raise FileExistsError(f'Output already exists: {out}')
    records,audit=index_sources(train_dirs,test_dirs,provenance,image_manifest,pixel_store)
    records=_exclude(records,exclusions,audit)
    _assign_splits(records,validation_fraction,seed)
    chars=_supported(records,audit)
    out.mkdir(parents=True);(out/'cache').mkdir()
    _add_blanks(records,out,seed,pixel_store)
    records.sort(key=lambda r:r['image_id'])
    for r in records:r['eligible']=r['kind']=='blank' or r['label'] in chars
    audit['writer_independence']='verified' if all(r['writer_id'] for r in records if r['kind']=='handwritten') else 'unknown'
    audit['source_summary']=source_summary(records,chars)
    audit['split_counts']={s:dict(Counter(r['kind'] for r in records if r['split']==s and r['eligible'])) for s in SPLITS}
    audit['unique_normalized_images']={s:len({r['normalized_sha256'] for r in records if r['split']==s and r['eligible']}) for s in SPLITS}
    manifests={};pair_counts={};acceptance=[];accept_axes=Counter();accept_images=set()
    for split in SPLITS:
        eligible=[r for r in records if r['split']==split and r['eligible']]
        cache=np.lib.format.open_memmap(out/'cache'/f'{split}.npy',mode='w+',dtype=np.uint8,shape=(len(eligible),64,64))
        for i,r in enumerate(eligible):
            pixel_store.seek(r['_pixel_offset'])
            raw=pixel_store.read(64*64)
            if len(raw)!=64*64:raise DataError('Temporary pixel store truncated')
            cache[i]=np.frombuffer(raw,np.uint8).reshape(64,64);r['cache_index']=i
        cache.flush();del cache
        pairs=_pairs(records,chars,seed,split)
        path=out/f'{split}_pairs.jsonl'
        with path.open('w') as stream:
            for pair in pairs:stream.write(canonical(pair)+'\n')
        manifests[path.name]=file_digest(path);manifests[f'cache/{split}.npy']=file_digest(out/'cache'/f'{split}.npy')
        pair_counts[split]=dict(Counter(p['category'] for p in pairs))
        if split=='test':
            for p in pairs:
                if p['category']=='near_negative' and accept_axes[p['near_axis']]<10 and p['image_id'] not in accept_images:
                    acceptance.append(p['pair_id']);accept_images.add(p['image_id']);accept_axes[p['near_axis']]+=1
    source_files={}
    with (out/'images.jsonl').open('w') as stream:
        for r in records:
            row={k:v for k,v in r.items() if not k.startswith('_') and k!='requested_split'}
            absolute=Path(row['source_ref']['path'])
            row['source_ref']={**row['source_ref'],'path':os.path.relpath(absolute,out)}
            source_files[row['source_ref']['path']]=row['source_ref']['file_sha256']
            stream.write(canonical(row)+'\n')
    manifests['images.jsonl']=file_digest(out/'images.jsonl')
    audit['pair_counts']=pair_counts
    insufficient=[f'{s}:{c}' for s in ['validation','test'] for c in CATEGORIES[:3] if pair_counts[s].get(c,0)<min_pairs]
    insufficient.extend(f'{s}:blank_images' for s in ['validation','test'] if audit['split_counts'][s].get('blank',0)<100)
    if len(acceptance)<30 and min_pairs>=1000:insufficient.append('acceptance_30_images')
    audit['insufficient']=insufficient
    dataset={'schema_version':1,'dataset_id':'ds1-'+digest_value([seed,chars,sorted((r['image_id'],r['split']) for r in records),pair_counts]),
             'seed':seed,'split_policy':'known-writer-content-lineage-v1','component_order_version':'unicode-hangul-v1',
             'supported_characters':chars,'writer_independence':audit['writer_independence'],'manifests':manifests,
             'source_files':source_files,'exclusions_sha256':file_digest(exclusions) if exclusions else None,
             'provenance_sha256':file_digest(provenance) if provenance else None,'minimum_pair_count_used':min_pairs,
             'acceptance_pair_ids':acceptance,'audit':audit,'acceptance_counts_ready':not insufficient and min_pairs>=1000}
    dataset['definition_sha256']=digest_value(dataset)
    write_json(out/'audit.json',audit);write_json(out/'dataset.json',dataset)
    if insufficient:raise QualityError(f'Acceptance counts not met: {", ".join(insufficient)}; audit saved at {out}')
    return dataset


def load_definition(root):
    root=Path(root);metadata=json.loads((root/'dataset.json').read_text())
    expected=metadata.pop('definition_sha256',None)
    if metadata.get('schema_version')!=1 or digest_value(metadata)!=expected:raise DataError('Dataset definition digest/schema mismatch')
    metadata['definition_sha256']=expected
    return metadata


def load_split(root,split,verify=True):
    if split not in SPLITS:raise DataError('Unknown split')
    root=Path(root);metadata=load_definition(root)
    if verify:
        for path in ['images.jsonl',f'{split}_pairs.jsonl',f'cache/{split}.npy']:
            if file_digest(root/path)!=metadata['manifests'][path]:raise DataError(f'Manifest/cache digest mismatch: {path}')
    images=[r for r in read_jsonl(root/'images.jsonl') if r['split']==split and r['eligible']]
    if verify:
        sources={r['source_ref']['path']:r['source_ref']['file_sha256'] for r in images}
        for path,digest in sources.items():
            if file_digest(root/path)!=digest:raise DataError('Source file digest mismatch')
    cache=np.load(root/'cache'/f'{split}.npy',mmap_mode='r')
    pairs=list(read_jsonl(root/f'{split}_pairs.jsonl'))
    image_map={r['image_id']:r for r in images};chars=metadata['supported_characters'];indices={c:i for i,c in enumerate(chars)}
    for p in pairs:
        if p['image_id'] not in image_map or p['expected_char'] not in indices or p['split']!=split:
            raise DataError('Invalid pair reference')
        r=image_map[p['image_id']]
        if p['target']!=int(r['label']==p['expected_char']) or p['expected_parts']!=list(decompose(p['expected_char'])):
            raise DataError('Invalid pair target/components')
        distance=sum(a!=b for a,b in zip(decompose(r['label']),p['expected_parts'])) if r['label'] else None
        expected_category='blank_negative' if r['kind']=='blank' else 'positive' if distance==0 else 'near_negative' if distance==1 else 'normal_negative'
        if p['category']!=expected_category:raise DataError('Invalid pair category')
    return {'metadata':metadata,'images':images,'image_map':image_map,'pixels':cache,'pairs':pairs,
            'image_indices':np.array([image_map[p['image_id']]['cache_index'] for p in pairs],np.int64),
            'expected_indices':np.array([indices[p['expected_char']] for p in pairs],np.int64),
            'targets':np.array([p['target'] for p in pairs],np.float32)}
