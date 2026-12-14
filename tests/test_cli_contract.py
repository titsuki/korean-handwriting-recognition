import json
import subprocess
import sys


def test_cli_help_and_invalid_arguments():
    result=subprocess.run([sys.executable,'-m','hangul_verifier','--help'],capture_output=True,text=True)
    assert result.returncode==0 and 'prepare' in result.stdout
    result=subprocess.run([sys.executable,'-m','hangul_verifier','nonsense'],capture_output=True,text=True)
    assert result.returncode==2


def test_prepare_invalid_source_is_structural_error(tmp_path):
    result=subprocess.run([sys.executable,'-m','hangul_verifier','prepare','--train-dir',str(tmp_path/'missing'),
                           '--test-dir',str(tmp_path/'missing-test'),'--out',str(tmp_path/'out')],
                          capture_output=True,text=True)
    assert result.returncode==1
    assert json.loads(result.stdout.splitlines()[-1])['status']=='error'
