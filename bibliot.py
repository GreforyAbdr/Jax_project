# -*- coding: utf-8 -*-
"""
Интерактивный просмотрщик результатов (топ уравнений + параметры потенциала).
Читает result_csv/<базис>/fttemps_all.csv (создаётся скриптом Sort_unated.py).

Запуск:  python Top_viewer.py
"""
import argparse
import csv
import sys
from pathlib import Path

# метрики для ранжирования: (код, колонка в CSV, подпись)
METRICS = [
    ("1", "Comp_Score",   "mdl_1 (katz)"),
    ("2", "Comp_Score_2", "mdl_2 (no_katz)"),
    ("3", "BIC",          "BIC"),
    ("4", "chi2",         "chi2"),
]
# колонки для вывода всех параметров потенциала
PARAM_COLS = [
    "chi2", "ns", "r", "dof",
    "BIC", "Comp_Score", "Comp_Score_2", "Katz", "Fisher",
    "k", "k_nodes", "lambda", "n", "a0",
    "phi_E", "phi_I", "log_As", "running_ns", "running_nt",
    "epsilon_I", "delta_I", "f_inf", "overfit",
    "status_ckpt", "status_katz", "status_nokatz", "status_fttemps",
]


def load_bases(out_root: Path):
    """Читает по одному ftemps_all.csv на базис. Возвращает (все_строки, [имена базисов])."""
    rows, bases = [], []
    for f in sorted(out_root.glob("*/fttemps_all.csv")):
        basis = f.parent.name
        with f.open("r", encoding="utf-8-sig") as fh:
            for rec in csv.DictReader(fh, delimiter=";"):
                rows.append(rec)
        bases.append(basis)
    return rows, bases


def to_float(val):
    try:
        return float(str(val).replace(",", "."))
    except (TypeError, ValueError):
        return None


def collect_potentials(rows):
    """Уникальные потенциалы: одна строка на (базис, сложность, прогон, уравнение).
    chi2 берём минимальный по попыткам."""
    pot = {}
    for rec in rows:
        key = (rec["basis"], rec["complexity"], rec["run"], rec["eq_name"])
        cur = pot.get(key)
        if cur is None:
            pot[key] = dict(rec)
        else:
            c_new, c_cur = to_float(rec["chi2"]), to_float(cur["chi2"])
            if c_new is not None and (c_cur is None or c_new < c_cur):
                pot[key] = dict(rec)
    return list(pot.values())


def choose(prompt, options):
    """Выбор цифрой из списка. Возвращает индекс или None (назад)."""
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        ans = input(prompt).strip()
        if ans in ("", "0"):
            return None
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            return int(ans) - 1
        print("  Введите номер из списка (или 0 — назад).")


def choose_number(prompt):
    while True:
        ans = input(prompt).strip()
        if ans.isdigit():
            return int(ans)
        print("  Введите целое число.")


def pick_metric():
    print("По какой метрике ранжировать?")
    for code, col, label in METRICS:
        print(f"  {code}. {label}")
    while True:
        ans = input("Цифра (Enter = mdl_1): ").strip() or "1"
        for code, col, label in METRICS:
            if code == ans:
                return col, label
        print("  Не поняла, введите цифру 1-4.")


def show_top(pots, metric_col, n, metric_label):
    """Печатает топ-N потенциалов по метрике. Возвращает список показанных строк."""
    def sort_key(rec):
        v = to_float(rec.get(metric_col))
        return (1, 0.0) if v is None else (0, v)   # пустые — в конец

    ranked = sorted(pots, key=sort_key)[:n]

    if not ranked:
        print("  Пусто.")
        return []
    w_eqname = max(4, max(len(p["eq_name"]) for p in ranked))
    w_eq_str = 24
    print(f"\nТоп-{len(ranked)} по {metric_label} (меньше = лучше):\n")
    hdr = (f"{'№':>3}  {'Eq':<{w_eqname}}  {'уравнение':<{w_eq_str}}  "
           f"{'mdl_1':>10}  {'mdl_2':>10}  {'chi2':>12}  {'BIC':>12}  прогон")
    print(hdr)
    print("-" * len(hdr))
    shown = []
    for i, p in enumerate(ranked, 1):
        cs1, cs2 = p.get("Comp_Score", ""), p.get("Comp_Score_2", "")
        cs1 = f"{to_float(cs1):.4f}" if to_float(cs1) is not None else "—"
        cs2 = f"{to_float(cs2):.4f}" if to_float(cs2) is not None else "—"
        chi2v, bicv = p.get("chi2", ""), p.get("BIC", "")
        chi2s = f"{to_float(chi2v):.6f}" if to_float(chi2v) is not None else "—"
        bics = f"{to_float(bicv):.6f}" if to_float(bicv) is not None else "—"
        eq_str = p["equation"][:w_eq_str]
        loc = f'{p["basis"]}/{p["complexity"]}/{p["run"]}'
        print(f"{i:>3}  {p['eq_name']:<{w_eqname}}  {eq_str:<{w_eq_str}}  "
              f"{cs1:>10}  {cs2:>10}  {chi2s:>12}  {bics:>12}  {loc}")
        shown.append(p)
    return shown


def show_params(rec):
    print(f"\n=== {rec['eq_name']}: {rec['equation']} ===")
    print(f"место: {rec['basis']}/{rec['complexity']}/{rec['run']} "
          f"(файл {rec.get('file') or '—'}, попытка {rec.get('attempt') or '—'})")
    for col in PARAM_COLS:
        val = rec.get(col, "")
        if val != "":
            print(f"  {col:<14} = {val}")
    empty = [c for c in PARAM_COLS if rec.get(c, "") == ""]
    if empty:
        print(f"  (пусто в CSV: {', '.join(empty)})")


def ask_basis(bases):
    """Выбор базиса: 1..n — базисы, n+1 — все базисы. Возвращает имя базиса или None (все)."""
    print("По каким базисам смотреть?")
    idx = choose("Цифра (Enter = все): ", bases + ["все базисы"])
    if idx is None or idx == len(bases):
        return None
    return bases[idx]


def main():
    parser = argparse.ArgumentParser(description="Топ уравнений и параметры потенциалов")
    parser.add_argument("--out", type=Path, default=None,
                        help="Папка с CSV (по умолчанию result_csv рядом со скриптом)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    out_root = args.out if args.out is not None else script_dir / "result_csv"

    rows, bases = load_bases(out_root)
    if not rows:
        print(f"Не найдено ни одного ftemps_all.csv в {out_root.resolve()}")
        print("Сначала запустите Sort_unated.py")
        return

    pots_all = collect_potentials(rows)
    print(f"Загружено: {len(rows)} строк, {len(pots_all)} уравнений, "
          f"базисы: {', '.join(bases)}")

    while True:
        print("\n=== Что сделать? ===")
        print("  1. Топ уравнений")
        print("  2. Найти уравнение по имени")
        print("  0. Выход")
        ans = input("Цифра: ").strip()
        if ans in ("0", ""):
            break
        elif ans == "1":
            basis = ask_basis(bases)
            pots = [p for p in pots_all if basis is None or p["basis"] == basis]
            if not pots:
                print("  Для этого базиса записей нет.")
                continue
            metric_col, metric_label = pick_metric()
            n = choose_number("Топ сколько? ")
            shown = show_top(pots, metric_col, n, metric_label)
            while shown:
                idx = choose_number(
                    "\n№ строки — вывести все параметры (0 — назад): ")
                if idx == 0 or idx > len(shown):
                    break
                show_params(shown[idx - 1])
        elif ans == "2":
            basis = ask_basis(bases)
            pots = [p for p in pots_all if basis is None or p["basis"] == basis]
            q = input("Часть имени или уравнения (Enter — все): ").strip().lower()
            found = [p for p in pots
                     if not q or q in p["eq_name"].lower() or q in p["equation"].lower()]
            if not found:
                print("  Ничего не нашлось.")
                continue
            shown = show_top(found, "chi2", min(len(found), 20), "chi2")
            while shown:
                idx = choose_number(
                    "\n№ строки — вывести все параметры (0 — назад): ")
                if idx == 0 or idx > len(shown):
                    break
                show_params(shown[idx - 1])
        else:
            print("  Введите 1, 2 или 0.")


if __name__ == "__main__":
    main()
