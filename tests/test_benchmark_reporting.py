import json
import os
from types import SimpleNamespace

import pytest

from hangul_verifier.data import QualityError
from hangul_verifier.reporting import benchmark


def test_missing_runtime_preserves_incomparable_report(tmp_path):
    args=SimpleNamespace(out=tmp_path/'out',count=1000,warmup=20,runtime_report=tmp_path/'missing')
    with pytest.raises(QualityError):benchmark(args)
    assert json.loads((args.out/'report.json').read_text())['status']=='incomparable'
    assert (args.out/'report.md').exists()


def test_dead_server_preserves_failure_evidence(tmp_path):
    runtime=tmp_path/'runtime.json';runtime.write_text(json.dumps({'pid':999999999}))
    args=SimpleNamespace(out=tmp_path/'out',count=1000,warmup=20,runtime_report=runtime)
    with pytest.raises(QualityError):benchmark(args)
    assert json.loads((args.out/'report.json').read_text())['status']=='failed'
    assert (args.out/'report.md').exists()
