import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hangul_verifier.data import DataError, prepare_dataset, read_hgu1


def write_hgu(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as stream:
        stream.write(b'HGU1    ')
        for label,pixels in records:
            h,w=pixels.shape
            stream.write(label.encode('euc-kr')+bytes([w,h,0,0])+pixels.tobytes())


def make_sources(root):
    rng=np.random.default_rng(23)
    for split,n in [('train',40),('test',12)]:
        for label in ['가','거','나','너']:
            write_hgu(root/split/f'{ord(label)}.hgu1',[
                (label,rng.integers(0,256,(16,16),dtype=np.uint8)) for _ in range(n)])
    return root/'train',root/'test'


def test_hgu_multirecord_and_corruption(tmp_path):
    path=tmp_path/'good.hgu1'
    write_hgu(path,[('가',np.zeros((3,4),dtype=np.uint8)),('각',np.ones((4,5),dtype=np.uint8))])
    records=list(read_hgu1(path))
    assert [r['label'] for r in records]==['가','각']
    assert records[1]['pixels'].shape==(4,5)
    raw=path.read_bytes()
    for i,broken in enumerate([raw[:-1],raw[:10],b'BADMAGIC'+raw[8:],raw[:12]+bytes([1])+raw[13:]]):
        bad=tmp_path/f'bad{i}.hgu1';bad.write_bytes(broken)
        with pytest.raises(DataError): list(read_hgu1(bad))


def test_prepare_is_deterministic_disjoint_and_covers_expected_labels(tmp_path):
    train,test=make_sources(tmp_path/'raw')
    a=prepare_dataset([train],[test],tmp_path/'a',validation_fraction=.25,min_pairs=1)
    b=prepare_dataset([train],[test],tmp_path/'b',validation_fraction=.25,min_pairs=1)
    assert a['dataset_id']==b['dataset_id']
    assert a['supported_characters']==['가','거','나','너']
    for split in ['train','validation','test']:
        pa=(tmp_path/'a'/f'{split}_pairs.jsonl').read_text()
        pb=(tmp_path/'b'/f'{split}_pairs.jsonl').read_text()
        assert pa==pb
        pairs=[json.loads(line) for line in pa.splitlines()]
        for category in ['positive','near_negative','normal_negative']:
            assert {p['expected_char'] for p in pairs if p['category']==category}==set(a['supported_characters'])
    images=[json.loads(line) for line in (tmp_path/'a'/'images.jsonl').read_text().splitlines()]
    hashes={split:{i['normalized_sha256'] for i in images if i['split']==split} for split in ['train','validation','test']}
    assert not hashes['train']&hashes['validation']
    assert not hashes['train']&hashes['test']
    assert not hashes['validation']&hashes['test']
    assert a['writer_independence']=='unknown'
    with pytest.raises(FileExistsError): prepare_dataset([train],[test],tmp_path/'a',min_pairs=1)


def test_cross_test_duplicate_fails_instead_of_moving_it(tmp_path):
    train,test=make_sources(tmp_path/'raw')
    duplicate=list(read_hgu1(train/f'{ord("가")}.hgu1'))[0]['pixels']
    write_hgu(test/'duplicate.hgu1',[('가',duplicate)])
    with pytest.raises(DataError,match='overlap|cross|重複'):
        prepare_dataset([train],[test],tmp_path/'out',validation_fraction=.25,min_pairs=1)


def test_conflict_requires_explicit_whole_group_exclusion(tmp_path):
    import hashlib
    from hangul_verifier.images import resize_image
    train,test=make_sources(tmp_path/'raw')
    image=np.zeros((16,16),dtype=np.uint8)
    write_hgu(train/'conflict.hgu1',[('가',image),('나',image)])
    with pytest.raises(DataError,match='(?i)conflict|矛盾'):
        prepare_dataset([train],[test],tmp_path/'failed',validation_fraction=.25,min_pairs=1)
    digest=hashlib.sha256(resize_image(Image.fromarray(image)).tobytes()).hexdigest()
    exclusions=tmp_path/'exclusions.jsonl'
    exclusions.write_text(json.dumps({'normalized_sha256':digest,'expected_labels':['가','나'],
                                      'reason':'Conflicting labels','evidence':'fixture'})+'\n')
    result=prepare_dataset([train],[test],tmp_path/'clean',validation_fraction=.25,
                           exclusions=exclusions,min_pairs=1)
    assert result['audit']['excluded_images']==2
    assert result['exclusions_sha256']


def test_metadata_index_does_not_retain_source_pixel_arrays(tmp_path):
    from hangul_verifier.data import index_sources
    train,test=make_sources(tmp_path/'raw')
    records,_=index_sources([train],[test])
    assert records and all('_pixels' not in r for r in records)
    assert all(not isinstance(v,np.ndarray) for r in records for v in r.values())


def test_streamed_prepare_preserves_fixed_pairs_and_pixels_and_closes_storage(tmp_path,monkeypatch):
    from hangul_verifier import data
    actual=data.tempfile.TemporaryFile;opened=[]
    def tracked(*args,**kwargs):
        f=actual(*args,**kwargs);opened.append(f);return f
    monkeypatch.setattr(data.tempfile,'TemporaryFile',tracked)
    train,test=make_sources(tmp_path/'raw')
    d=prepare_dataset([train],[test],tmp_path/'data',validation_fraction=.25,min_pairs=1)
    assert d['dataset_id']=='ds1-90e0b593ea6d268f1d310890ebdab8dfa0a4b820203b0356b477dfb8e1609501'
    assert d['manifests']['train_pairs.jsonl']=='1a0d45295df085de65385808f7e0f1464f73f7746f7347825dbecd56a70b04f9'
    assert d['manifests']['cache/train.npy']=='e9cdcf11b95ac491cc443c311ae9574bcf4591b038425f379b9246340d53afa9'
    assert d['manifests']['cache/validation.npy']=='fe9dc2d48036f2c946a1705991d87231be690e817b141592ac3232224ba966a0'
    assert d['manifests']['cache/test.npy']=='66fd3de1fa2802442cd2aa0255fae14ffef9bc229442f737fe8819c10cef038a'
    assert opened and all(f.closed for f in opened)
    broken=tmp_path/'bad';broken.mkdir();(broken/'bad.hgu1').write_bytes(b'bad')
    with pytest.raises(DataError):prepare_dataset([broken],[test],tmp_path/'failed')
    assert all(f.closed for f in opened)


def test_known_writer_groups_and_origins_remain_in_one_split(tmp_path):
    train,test=make_sources(tmp_path/'raw');provenance=tmp_path/'provenance.jsonl';rows=[]
    for split,folder in [('pool',train),('test',test)]:
        for path in sorted(folder.glob('*.hgu1')):
            for r in read_hgu1(path):
                group=r['record_index']//4
                rows.append({'source_path':str(path),'record_index':r['record_index'],
                             'writer_id':f'{split}-writer-{group}','origin_id':f'{split}-origin-{group}'})
    provenance.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    d=prepare_dataset([train],[test],tmp_path/'out',validation_fraction=.25,provenance=provenance,min_pairs=1)
    images=[r for r in map(json.loads,(tmp_path/'out'/'images.jsonl').read_text().splitlines()) if r['kind']=='handwritten']
    assert d['writer_independence']=='verified'
    for field in ['writer_id','origin_id']:
        groups={}
        for r in images:groups.setdefault(r[field],set()).add(r['split'])
        assert all(len(splits)==1 for splits in groups.values())
    assert d['audit']['source_summary']['writer_count']==13


@pytest.mark.parametrize('field',['writer_id','origin_id'])
def test_shared_identity_across_official_test_fails(tmp_path,field):
    train,test=make_sources(tmp_path/'raw');path=tmp_path/'identity.jsonl'
    rows=[{'source_path':str(next(folder.glob('*.hgu1'))),'record_index':0,field:'shared'} for folder in [train,test]]
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(DataError,match='overlap'):prepare_dataset([train],[test],tmp_path/'out',provenance=path,min_pairs=1)


def test_audit_exposes_each_character_candidates_and_unknown_writer_count(tmp_path):
    train,test=make_sources(tmp_path/'raw');d=prepare_dataset([train],[test],tmp_path/'out',validation_fraction=.25,min_pairs=1)
    summary=d['audit']['source_summary']
    assert summary['writer_count'] is None and summary['unknown_writer_images']==208
    assert summary['synthetic_image_fraction']==0
    assert summary['cross_split_group_overlap_count']==0
    assert set(summary['by_character'])==set(d['supported_characters'])
    for char,counts in summary['by_character'].items():
        assert counts['near_candidate_characters']==2 and counts['normal_candidate_characters']==1
        for split in ['train','validation','test']:
            assert counts['splits'][split]['handwritten_positive_images']>0
            assert counts['splits'][split]['near_candidate_images']>0
            assert counts['splits'][split]['normal_candidate_images']>0
