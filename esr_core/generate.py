#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os, sys, re, json, warnings
from datetime import datetime
warnings.filterwarnings("ignore")

import esr_core.esr_main as my_esr_main
import esr

# Базовые настройки
BASIS_SETS = {
    'keep_duplicates': [
        ["x", "a"],
        ["square", "exp", "inv", "sqrt_abs", "log_abs"],
        ["+", "*", "-", "/", "pow"]
    ],
    'core_maths': [
        ["x", "a"],
        ["inv"],
        ["+", "*", "-", "/", "pow"]
    ],
    'ext_maths': [
        ["x", "a"],
        ["inv", "sqrt_abs", "square", "exp"],
        ["+", "*", "-", "/", "pow"]
    ],
    'osc_maths': [
        ["x", "a"],
        ["inv", "sin"],
        ["+", "*", "-", "/", "pow"]
    ],
    'base10_maths': [
        ["x", "a"],
        ["tenexp", "inv", "log10_abs"],
        ["+", "*", "-", "/", "pow"]
    ],
    'base_e_maths': [
        ["x", "a"],
        ["inv", "exp", "log_abs"],
        ["+", "*", "-", "/", "pow"]
    ],
    'torsion_maths': [
        ["x", "a"],
        ["inv", "exp", "log_abs", "cosh", "sinh"],
        ["+", "*", "-", "/", "pow"]
    ]
}
DEFAULT_BASIS = BASIS_SETS['torsion_maths']

ALLOWED_FUNCS = ["sin", "cos", "tan", "exp", "log", "log_abs", 
                 "sqrt", "cosh", "sinh", "tanh", "inv", "square", "pow"]

def is_valid_equation(eq_str):
    s = str(eq_str).strip().replace("'", "").replace('"', "")
    if 'zoo' in s or 'nan' in s or 'Abs' in s: return False
    if 'x' not in s: return False
    
    s_clean = re.sub(r'\ba\d+\b', 'PARAM', s)
    s_clean = re.sub(r'\b(' + '|'.join(ALLOWED_FUNCS) + r')\b', '', s_clean)
    s_clean = s_clean.replace('x', '').replace('PARAM', '')
    s_clean = re.sub(r'[\+\-\*\/\(\), \s\.\_\^]', '', s_clean)
    
    return len(s_clean) == 0

def generate_artifact(runname, comp, basis_functions):
    print(f"\n⏳ Запуск генерации для базиса '{runname}', comp={comp}...")
    print(f"📦 Используемый базис:")
    print(f"   Type0 (переменные): {basis_functions[0]}")
    print(f"   Type1 (функции):    {basis_functions[1]}")
    print(f"   Type2 (операторы):  {basis_functions[2]}")
    
    my_esr_main.main(runname, comp, basis_functions)
    
    esr_dir = os.path.dirname(esr.__file__)
    file_path = os.path.join(esr_dir, 'function_library', runname, f'compl_{comp}', f'unique_equations_{comp}.txt')
    
    if not os.path.exists(file_path):
        print(f"❌ ESR не создал файл {file_path}")
        return
        
    with open(file_path, 'r', encoding='utf-8') as f:
        raw_lines = f.readlines()
        
    fcn_list = [line.strip() for line in raw_lines if line.strip()]
    n_raw = len(fcn_list)
    print(f"  Получено сырых формул: {n_raw}")
    
    kept, rejected = [], []
    for eq in fcn_list:
        if is_valid_equation(eq):
            kept.append(eq.replace("'", "").replace('"', ""))
        else:
            rejected.append(eq)
            
    print(f"  После фильтра: {len(kept)} (отклонено {len(rejected)})")
    
    out_dir = f"artifacts/{runname}/comp_{comp}"
    os.makedirs(out_dir, exist_ok=True)
    
    with open(f"{out_dir}/equations.txt", 'w', encoding='utf-8') as f:
        f.write("\n".join(kept))
    with open(f"{out_dir}/rejected.txt", 'w', encoding='utf-8') as f:
        f.write("\n".join(rejected))
        
    meta = {
        "runname": runname, 
        "comp": comp, 
        "basis": basis_functions,  # СОХРАНЯЕМ БАЗИС СЮДА
        "timestamp": datetime.now().isoformat(),
        "n_raw": n_raw, "n_kept": len(kept), "n_rejected": len(rejected),
    }
    with open(f"{out_dir}/metadata.json", 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
        
    print(f"✅ Артефакт сохранен в: {out_dir}/")
    print(f"   (Базис автоматически записан в metadata.json)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python stage1_generate.py <runname> <comp> [JSON_basis]")
        sys.exit(1)
        
    runname = sys.argv[1]
    comp = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    
    # Если передан 3-й аргумент — парсим его как JSON-базис
    if len(sys.argv) > 3:
        try:
            basis_functions = json.loads(sys.argv[3])
            # F4: Валидация структуры
            if not (isinstance(basis_functions, list) and len(basis_functions) == 3):
                raise ValueError("Базис должен быть списком из 3 списков: [[x,a], [функции], [операторы]]")
            print(f"✨ Создан новый базис '{runname}' из аргументов командной строки!")
        except Exception as e:
            print(f"❌ Ошибка парсинга JSON: {e}")
            sys.exit(1)
    else:
        # Автоматически выбираем базис по имени
        if runname in BASIS_SETS:
            print(f"ℹ Базис не указан, используется предустановка для '{runname}'.")
            basis_functions = BASIS_SETS[runname]
        else:
            print(f"⚠️ Неизвестный runname '{runname}', используется DEFAULT_BASIS.")
            basis_functions = DEFAULT_BASIS

    generate_artifact(runname, comp, basis_functions)
