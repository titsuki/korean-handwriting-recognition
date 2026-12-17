from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from make_missing_hgu1 import write_hgu1,cmd_gen
from hangul_verifier.data import read_hgu1


def test_all_generated_images_roundtrip(tmp_path):
    path=tmp_path/'samples.hgu1'
    images=[Image.fromarray(np.full((16,24),v,np.uint8)) for v in [0,64,192]]
    write_hgu1('가',images,path)
    records=list(read_hgu1(path))
    assert len(records)==3
    assert [r['label'] for r in records]==['가']*3
    assert [int(r['pixels'][0,0]) for r in records]==[0,64,192]


@pytest.mark.parametrize('char',['갂','abc','ㄱ'])
def test_hgu1_explicitly_rejects_non_two_byte_euc_kr(char,tmp_path):
    path=tmp_path/'invalid.hgu1'
    with pytest.raises(ValueError,match='two-byte'):
        write_hgu1(char,[Image.new('L',(16,16))],path)
    assert not path.exists()


@pytest.mark.parametrize('size',[(0,16),(256,16),(16,256)])
def test_hgu1_rejects_unrepresentable_dimensions(size,tmp_path):
    path=tmp_path/'invalid.hgu1'
    with pytest.raises(ValueError,match='dimension'):
        write_hgu1('가',[Image.new('L',size)],path)
    assert not path.exists()


def test_generation_checks_parameters_before_rendering(tmp_path):
    args=SimpleNamespace(chars='가',num=0,img_size=64,train_ratio=.9,out_dir=str(tmp_path/'out'),fonts=[])
    with pytest.raises(ValueError,match='positive'):cmd_gen(args)
    assert not (tmp_path/'out').exists()
