import io

import torch
from PIL import Image
from fastapi.testclient import TestClient

from contract_helpers import validate_response
from hangul_verifier.api import create_app
from hangul_verifier.images import PREPROCESSING


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.seen=[]
    def forward(self,x,parts):
        self.seen.append(parts.detach().clone())
        return torch.where(parts[:,0]==0,torch.zeros_like(parts[:,0],dtype=torch.float32),
                           torch.full_like(parts[:,0],-2,dtype=torch.float32))


def runtime():
    return FakeModel(),{'supported_characters':['가','나'],'model_version':'fixture','preprocessing':PREPROCESSING,
                        'decision':{'threshold':.5},'evaluation':{'status':'not_evaluated','report_id':None}}


def png():
    stream=io.BytesIO();Image.new('L',(32,32),255).save(stream,format='PNG');return stream.getvalue()


def test_expected_reaches_same_model_and_score_boundary_is_inclusive():
    model,bundle=runtime()
    with TestClient(create_app(runtime=(model,bundle))) as client:
        a=client.post('/verify',files={'file':('sample.png',png(),'image/png')},data={'expected_char':'가'})
        b=client.post('/verify',files={'file':('sample.png',png(),'image/png')},data={'expected_char':'나'})
    assert a.status_code==b.status_code==200
    validate_response(a.json(),'CheckResult');validate_response(b.json(),'CheckResult')
    assert a.json()=={'expected_char':'가','correct':True,'score':.5,'threshold':.5,'model_version':'fixture'}
    assert not b.json()['correct']
    assert b.json()['score']<a.json()['score']
    assert len(model.seen)==2 and model.seen[1].tolist()==[[2,0,0]]
    assert 'parts' not in a.json()
