import os, sys, subprocess, shutil

def migrate_to_packages():
    """Превращает плоскую структуру в пакеты."""
    folders = ['physics', 'statistics', 'esr_core']
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        open(os.path.join(folder, '__init__.py'), 'w').close()
    
    moves = {
        'main_jax.py': 'physics/model.py',
        'original_impl.py': 'physics/reference.py',
        'model_selection.py': 'statistics/mdl.py',
        'check_physics.py': 'statistics/validation.py',
        'run_mcmc.py': 'statistics/mcmc.py',
        'run_profile.py': 'statistics/profile.py',
        'stage1_generate.py': 'esr_core/generate.py',
        'my_esr_main.py': 'esr_core/esr_main.py',
    }
    for old, new in moves.items():
        if os.path.exists(old) and not os.path.exists(new):
            shutil.move(old, new)
            
    # Исправляем импорты
    replacements = {
        r"from physics.model import": "from physics.model import",
        r"import physics.model as main_jax": "import physics.model as main_jax",
        r"from physics.reference import": "from physics.reference import",
        r"from statistics.mdl import": "from statistics.mdl import",
        r"from statistics.validation import": "from statistics.validation import",
        r"import esr_core.esr_main as my_esr_main": "import esr_core.esr_main as my_esr_main",
    }
    import re
    for root, dirs, files in os.walk('.'):
        if '__pycache__' in root: continue
        for file in files:
            if file.endswith('.py'):
                path = os.path.join(root, file)
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()
                changed = False
                for pattern, repl in replacements.items():
                    new_content = re.sub(pattern, repl, content)
                    if new_content != content:
                        content = new_content
                        changed = True
                if changed:
                    with open(path, 'w', encoding='utf-8') as f:
                        f.write(content)

def main():
    print("=" * 60)
    print("🚀 АВТОМАТИЧЕСКАЯ НАСТРОЙКА ОКРУЖЕНИЯ")
    print("=" * 60)
    
    os.environ["JAX_ENABLE_X64"] = "True"
    
    print("\n⏳ Шаг 1: Установка библиотек...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", 
        "jax[cuda12]", "numpy", "scipy", "sympy", "matplotlib", "pytest", "mpi4py", 
        "numpyro", "arviz", "corner", "-q"
    ], check=True)
    
    subprocess.run([sys.executable, "-m", "pip", "install", "git+https://github.com/DeaglanBartlett/ESR.git", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "git+https://github.com/DeaglanBartlett/katz.git", "-q"], check=True)
    
    print("✅ Библиотеки установлены!")
    
    print("\n⏳ Шаг 2: Копирование файлов из датасета...")
    SRC = None
    for root, dirs, files in os.walk('/kaggle/input'):
        if 'setup_env.py' in files:
            SRC = root
            break
            
    if SRC:
        DST = '/kaggle/working'
        for item in os.listdir(SRC):
            s = os.path.join(SRC, item)
            d = os.path.join(DST, item)
            if os.path.isdir(s):
                if os.path.exists(d): shutil.rmtree(d)
                shutil.copytree(s, d)
            else:
                shutil.copy2(s, d)
        print("✅ Файлы скопированы.")
        
        print("\n⏳ Шаг 3: Миграция в пакеты (если нужно)...")
        os.chdir(DST)
        migrate_to_packages()
        print("✅ Структура пакетов готова.")
    else:
        print("❌ Датасет не найден!")
        return
        
    print("\n✅ ОКРУЖЕНИЕ ГОТОВО! Запускайте: python launcher.py <runname> <comp>")

if __name__ == "__main__":
    main()
