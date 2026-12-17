"""Validate live responses against the separately maintained public contract."""
from pathlib import Path
import jsonschema
import yaml

CONTRACT=yaml.safe_load((Path(__file__).parents[1]/'specs/001-verify-hangul-match/contracts/openapi.yaml').read_text())


def validate_response(payload,name):
    schema={'$ref':f'#/components/schemas/{name}','components':CONTRACT['components']}
    jsonschema.Draft202012Validator(schema).validate(payload)
