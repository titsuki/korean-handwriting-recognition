import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from hangul_verifier.api import Metadata,create_app
from hangul_verifier.images import IMAGE_LIMITS
from test_api_success import runtime,png
from contract_helpers import validate_response


def test_metadata_matches_verification_and_exposes_quality_separately():
    with TestClient(create_app(runtime=runtime())) as client:
        metadata=client.get('/metadata');assert metadata.status_code==200
        data=metadata.json();validate_response(data,'Metadata');assert data['ready'] and data['quality_status']=='not_evaluated'
        assert data['report_id'] is None and data['supported_characters']==['가','나']
        assert data['image_limits']==IMAGE_LIMITS
        result=client.post('/verify',files={'file':('x.png',png())},data={'expected_char':'가'}).json()
        assert data['model_version']==result['model_version'] and data['threshold']==result['threshold']
        assert data['score_semantics']=='similarity_not_probability'
        assert 'path' not in str(data)
        data['quality_status']='passed'
        with pytest.raises(ValidationError):Metadata.model_validate(data)
        data['report_id']='real-report-reference'
        assert Metadata.model_validate(data).quality_status=='passed'


def test_generated_openapi_declares_upload_and_response_schemas():
    app=create_app(runtime=runtime());schema=app.openapi()
    operation=schema['paths']['/verify']['post']
    request=operation['requestBody']['content']['multipart/form-data']['schema']
    assert request['required']==['file','expected_char'] and request['additionalProperties'] is False
    assert set(operation['responses'])>={'200','400','413','415','422','503'}
    result=schema['components']['schemas']['CheckResult']
    assert set(result['required'])=={'expected_char','correct','score','threshold','model_version'}
