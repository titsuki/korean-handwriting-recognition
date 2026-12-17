"""Independent image recognition and conditional verification endpoints."""
from contextlib import asynccontextmanager
import logging
import math
import os
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI,Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,ConfigDict,Field,model_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
import torch

from .artifacts import load_bundle
from .hangul import InputError,decompose,normalize_expected
from .images import IMAGE_LIMITS,PREPROCESSING,decode_image,preprocess_image
from .recognition import load_recognizer, router as recognition_router

logger=logging.getLogger(__name__)


class CheckResult(BaseModel):
    model_config=ConfigDict(extra='forbid')
    expected_char:str=Field(min_length=1,max_length=1,pattern='^[가-힣]$')
    correct:bool
    score:float=Field(ge=0,le=1,allow_inf_nan=False)
    threshold:float=Field(ge=0,le=1,allow_inf_nan=False)
    model_version:str=Field(min_length=1)
    @model_validator(mode='after')
    def consistent(self):
        if self.correct!=(self.score>=self.threshold):raise ValueError('Inconsistent decision')
        return self


class ErrorDetail(BaseModel):
    model_config=ConfigDict(extra='forbid')
    code:Literal['invalid_request','invalid_image','input_too_large','unsupported_image_format',
                 'invalid_expected_char','unsupported_character','model_unavailable']
    message:str
    field:Literal['file','expected_char']|None


class ErrorResult(BaseModel):
    model_config=ConfigDict(extra='forbid')
    error:ErrorDetail


class ImageLimits(BaseModel):
    model_config=ConfigDict(extra='forbid')
    formats:list[str]
    max_file_bytes:Literal[5242880]
    max_request_bytes:Literal[6291456]
    max_width:Literal[2048]
    max_height:Literal[2048]
    max_pixels:Literal[4194304]
    single_frame:Literal[True]


class Metadata(BaseModel):
    model_config=ConfigDict(extra='forbid')
    ready:Literal[True]
    model_version:str=Field(min_length=1)
    supported_characters:list[str]
    threshold:float=Field(ge=0,le=1,allow_inf_nan=False)
    preprocessing_version:str
    score_semantics:Literal['similarity_not_probability']
    image_limits:ImageLimits
    quality_status:Literal['not_evaluated','passed','failed']
    report_id:str|None
    @model_validator(mode='after')
    def report_matches_status(self):
        if (self.quality_status=='not_evaluated' and self.report_id is not None) or (self.quality_status!='not_evaluated' and not self.report_id):
            raise ValueError('Invalid report reference')
        return self


def error_response(error):
    payload=ErrorResult(error=ErrorDetail(code=error.code,message=error.message,field=error.field))
    return JSONResponse(payload.model_dump(),status_code=error.status)


class BodyLimitMiddleware:
    """Buffer at most 6MiB before multipart parsing can create any temporary file."""
    def __init__(self,app):self.app=app
    async def __call__(self,scope,receive,send):
        if scope['type']!='http':return await self.app(scope,receive,send)
        chunks=[];size=0
        while True:
            message=await receive()
            if message['type']=='http.disconnect':return
            chunk=message.get('body',b'');size+=len(chunk)
            if size>IMAGE_LIMITS['max_request_bytes']:
                response=error_response(InputError('input_too_large','送信容量の上限を超えています。','file',413))
                return await response(scope,receive,send)
            chunks.append(chunk)
            if not message.get('more_body',False):break
        body=b''.join(chunks);del chunks;sent=False
        async def replay():
            nonlocal sent
            if not sent:
                sent=True;return {'type':'http.request','body':body,'more_body':False}
            return await receive()
        await self.app(scope,replay,send)


class EndpointMiddleware:
    """Keep the original /check upload and CORS policy separate from verification."""
    def __init__(self, app):
        self.recognition = CORSMiddleware(
            app, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
        )
        self.verification = CORSMiddleware(
            BodyLimitMiddleware(app), allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"]
        )

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"].endswith("/check"):
            return await self.recognition(scope, receive, send)
        return await self.verification(scope, receive, send)


def _predict(model,bundle,image,expected):
    with torch.inference_mode():
        x=preprocess_image(image).unsqueeze(0)
        parts=torch.tensor([decompose(expected)],dtype=torch.long)
        logits=model(x,parts)
        if not torch.isfinite(logits).all():
            raise InputError('model_unavailable','照合モデルを利用できません。',None,503)
        score=float(logits.sigmoid().item())
    threshold=bundle['decision']['threshold']
    if not math.isfinite(score) or not 0<=score<=1:
        raise InputError('model_unavailable','照合モデルを利用できません。',None,503)
    return CheckResult(expected_char=expected,correct=score>=threshold,score=score,
                       threshold=threshold,model_version=bundle['model_version'])


def create_app(checkpoint=None,runtime=None):
    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(1)
        if torch.get_num_interop_threads()!=1:
            try:torch.set_num_interop_threads(1)
            except RuntimeError:logger.info('Interop threads already initialized')
        app.state.recognizer = None
        try:
            app.state.recognizer = load_recognizer()
        except FileNotFoundError:
            logger.info('No recognition checkpoint configured for /check')
        except Exception:
            logger.exception('Recognizer unavailable at startup')
        app.state.runtime=None
        if runtime is not None:
            model,bundle=runtime;model.eval();app.state.runtime=(model,bundle)
        else:
            path=Path(checkpoint or os.environ.get('VERIFIER_CHECKPOINT','artifacts/verifier.pt'))
            try:
                if path.is_file():
                    app.state.runtime = load_bundle(path, require_verifier=True)
                else:
                    logger.info('No verification checkpoint configured for /verify')
            except Exception:
                logger.exception('Verifier unavailable at startup')
        report_path=os.environ.get('VERIFIER_RUNTIME_REPORT')
        if report_path:
            from .data import file_digest,write_json
            from .reporting import cpu_runtime
            try:
                workers=int(sys.argv[sys.argv.index('--workers')+1]) if '--workers' in sys.argv else 1
                information={**cpu_runtime(),'pid':os.getpid(),'device':'cpu','workers':workers,
                             'ready':app.state.runtime is not None,
                             'model_version':app.state.runtime[1]['model_version'] if app.state.runtime else None,
                             'requirements_lock_sha256':file_digest('requirements-lock.txt')}
                Path(report_path).parent.mkdir(parents=True,exist_ok=True)
                write_json(report_path,information)
            except Exception:logger.exception('Runtime attestation could not be written')
        try:
            yield
        finally:
            app.state.runtime=None
            del app.state.recognizer
    app=FastAPI(title='Hangul Recognition and Verification',version='1.0.0',lifespan=lifespan)
    app.include_router(recognition_router)
    app.add_middleware(EndpointMiddleware)
    @app.exception_handler(InputError)
    async def input_error(request,error):return error_response(error)
    responses={status:{'model':ErrorResult} for status in [400,413,415,422,503]}
    request_body={'requestBody':{'required':True,'content':{'multipart/form-data':{'schema':{
        'type':'object','additionalProperties':False,'required':['file','expected_char'],
        'properties':{'file':{'type':'string','format':'binary'},
                      'expected_char':{'type':'string','minLength':1,'maxLength':64}}}}}}}
    @app.post('/verify',response_model=CheckResult,responses=responses,openapi_extra=request_body)
    async def verify(request:Request):
        runtime=getattr(request.app.state,'runtime',None)
        if runtime is None:raise InputError('model_unavailable','照合モデルを利用できません。',None,503)
        try:
            async with request.form(max_files=1,max_fields=1) as form:
                items=form.multi_items()
                if len(items)!=2 or {key for key,_ in items}!={'file','expected_char'}:
                    raise InputError('invalid_request','fileとexpected_charを各1つ指定してください。',None,422)
                file=form['file'];expected=form['expected_char']
                if not isinstance(file,UploadFile) or not isinstance(expected,str):
                    raise InputError('invalid_request','画像ファイルと期待する文字を指定してください。',None,422)
                expected=normalize_expected(expected)
                if expected not in runtime[1]['supported_characters']:
                    raise InputError('unsupported_character','指定された文字は現在の対応範囲に含まれていません。','expected_char',422)
                raw=await file.read(IMAGE_LIMITS['max_file_bytes']+1)
                image=decode_image(raw)
                try:return await run_in_threadpool(_predict,*runtime,image,expected)
                except InputError:raise
                except Exception as error:
                    logger.exception('Inference failed')
                    raise InputError('model_unavailable','照合モデルを利用できません。',None,503) from error
        except HTTPException as error:
            status=422 if 'Too many' in str(error.detail) else 400
            raise InputError('invalid_request','送信形式を確認してください。',None,status) from error
    @app.get('/metadata',response_model=Metadata,responses={503:{'model':ErrorResult}})
    async def metadata(request:Request):
        runtime=getattr(request.app.state,'runtime',None)
        if runtime is None:raise InputError('model_unavailable','照合モデルを利用できません。',None,503)
        bundle=runtime[1]
        return Metadata(ready=True,model_version=bundle['model_version'],supported_characters=bundle['supported_characters'],
                        threshold=bundle['decision']['threshold'],preprocessing_version=bundle['preprocessing']['version'],
                        score_semantics='similarity_not_probability',image_limits=IMAGE_LIMITS,
                        quality_status=bundle['evaluation']['status'],report_id=bundle['evaluation']['report_id'])
    return app
