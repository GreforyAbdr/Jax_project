import os
import sys
import subprocess
import pytest

WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORK)

# Обновленный список путей к файлам после рефакторинга
SCRIPTS = [
    'physics/model.py', 
    'physics/reference.py',
    'statistics/mdl.py', 
    'statistics/validation.py',
    'statistics/mcmc.py',
    'statistics/profile.py',
    'esr_core/generate.py', 
    'esr_core/esr_main.py',
    'test_equivalence.py',
    'launcher.py',
]

@pytest.mark.parametrize("script", SCRIPTS)
def test_script_syntax_valid(script):
    path = os.path.join(WORK, script)
    if not os.path.exists(path):
        pytest.skip(f"{script} отсутствует")
    
    # Проверяем, что синтаксис Python валиден
    r = subprocess.run(
        [sys.executable, "-c", f"import ast; ast.parse(open({path!r}, encoding='utf-8').read())"],
        capture_output=True, text=True, timeout=30,
    )
    assert r.returncode == 0, f"{script}: синтаксис сломан:\n{r.stderr}"

@pytest.mark.parametrize("script", ['statistics/mcmc.py', 'statistics/profile.py'])
def test_argparse_help(script):
    path = os.path.join(WORK, script)
    if not os.path.exists(path):
        pytest.skip(f"{script} отсутствует")
    
    # Проверяем, что скрипт отвечает на --help
    r = subprocess.run(
        [sys.executable, path, "--help"],
        capture_output=True, text=True, timeout=30,
    )
    # argparse обычно выходит с кодом 0 на --help
    assert r.returncode == 0, f"{script}: --help упал:\n{r.stderr}"

def test_stage1_no_args_exits_cleanly():
    path = os.path.join(WORK, 'esr_core/generate.py')
    if not os.path.exists(path):
        pytest.skip("esr_core/generate.py отсутствует")
    r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=30)
    assert r.returncode != 0
    assert "Использование" in r.stdout or "Usage" in r.stdout

def test_launcher_imports_main():
    path = os.path.join(WORK, 'launcher.py')
    if not os.path.exists(path):
        pytest.skip("launcher.py отсутствует")
    sys.path.insert(0, WORK)
    import launcher
    assert hasattr(launcher, 'main')
