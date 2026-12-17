import asyncio
import io

import pytest
import torch
from PIL import Image
from fastapi.testclient import TestClient

from hangul_verifier.api import BodyLimitMiddleware,create_app
from hangul_verifier.images import IMAGE_LIMITS
from test_api_success import png,runtime
from contract_helpers import validate_response


def check_error(response,status,code):
    assert response.status_code==status,response.text
    data=response.json()
    validate_response(data,'ErrorResult')
    assert data['error']['code']==code
    assert set(data)=={'error'} and set(data['error'])=={'code','message','field'}


@pytest.mark.parametrize('expected',['','가나','ㄱ',' 가','가 ','A'])
def test_invalid_expected(expected):
    with TestClient(create_app(runtime=runtime())) as client:
        check_error(client.post('/verify',files={'file':('x.png',png())},data={'expected_char':expected}),422,'invalid_expected_char')


def test_unsupported_differs_from_invalid_and_unicode_is_equivalent():
    with TestClient(create_app(runtime=runtime())) as client:
        check_error(client.post('/verify',files={'file':('x.png',png())},data={'expected_char':'각'}),422,'unsupported_character')
        a=client.post('/verify',files={'file':('x.png',png())},data={'expected_char':'가'})
        b=client.post('/verify',files={'file':('x.png',png())},data={'expected_char':'가'})
        assert a.json()==b.json()


def test_missing_extra_and_duplicate_fields():
    with TestClient(create_app(runtime=runtime())) as client:
        for request in [dict(data={'expected_char':'가'}),dict(files={'file':('x.png',png())}),
                        dict(files={'file':('x.png',png())},data={'expected_char':'가','extra':'bad'}),
                        dict(files=[('file',('x.png',png())),('expected_char',(None,'가')),('expected_char',(None,'나'))])]:
            check_error(client.post('/verify',**request),422,'invalid_request')


def test_image_errors_file_limit_and_dimensions():
    gif=io.BytesIO();Image.new('L',(8,8)).save(gif,format='GIF')
    big=io.BytesIO();Image.new('L',(2049,1)).save(big,format='PNG')
    with TestClient(create_app(runtime=runtime())) as client:
        for raw,status,code in [(b'',400,'invalid_image'),(b'broken',400,'invalid_image'),
                                (png()[:30],400,'invalid_image'),(gif.getvalue(),415,'unsupported_image_format'),
                                (big.getvalue(),413,'input_too_large'),
                                (b'x'*(IMAGE_LIMITS['max_file_bytes']+1),413,'input_too_large')]:
            check_error(client.post('/verify',files={'file':('x.png',raw)},data={'expected_char':'가'}),status,code)
        check_error(client.post('/verify',files={'file':('x.png',b'x'*(IMAGE_LIMITS['max_request_bytes']+1))},
                                data={'expected_char':'가'},headers={'Content-Length':'1'}),413,'input_too_large')


def test_chunked_body_limit_precedes_parser():
    called=[];messages=[{'type':'http.request','body':b'x'*(2*1024*1024),'more_body':True} for _ in range(4)]
    sent=[]
    async def forbidden(scope,receive,send):called.append(True)
    async def receive():return messages.pop(0)
    async def send(message):sent.append(message)
    asyncio.run(BodyLimitMiddleware(forbidden)({'type':'http'},receive,send))
    assert not called
    assert next(m for m in sent if m['type']=='http.response.start')['status']==413


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite_inference_is_unavailable(value):
    class Broken(torch.nn.Module):
        def forward(self,x,parts):return torch.tensor([value])
    _,bundle=runtime()
    with TestClient(create_app(runtime=(Broken(),bundle))) as client:
        check_error(client.post('/verify',files={'file':('x.png',png())},data={'expected_char':'가'}),503,'model_unavailable')


def test_missing_bundle_is_unready(tmp_path):
    with TestClient(create_app(checkpoint=tmp_path/'missing.pt')) as client:
        check_error(client.get('/metadata'),503,'model_unavailable')
        check_error(client.post('/verify',files={'file':('x.png',png())},data={'expected_char':'가'}),503,'model_unavailable')
