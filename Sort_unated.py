import argparse
import csv
import json
import re
from pathlib import Path

# Порядок колонок: идентификация -> качество -> оценочные метрики -> параметры -> статусы
FIELDNAMES = [
    "basis", "complexity", "run", "file", "attempt",
    "equation", "eq_name",
    "chi2", "ns", "r", "dof",
    "BIC", "Comp_Score", "Comp_Score_2", "Katz", "Fisher",
    "k", "k_nodes", "lambda", "n", "a0",
    "phi_E", "phi_I", "log_As", "running_ns", "running_nt",
    "epsilon_I", "delta_I", "f_inf", "overfit",
    "status_ckpt", "status_katz", "status_nokatz", "status_fttemps",
]

# ---------- регулярки ----------
ATTEMPT_RE = re.compile(
    r"Attempt\s+(\d+):\s*chi2=([-\d.eE+]+)\s+ns=([-\d.eE+]+)\s+r=([-\d.eE+]+)"
)
FT_HEADER_EQ_RE = re.compile(r"^#\s*Уравнение\s*:\s*(.+)$")
FTTEMPS_RE = re.compile(r"^fttemps_eq(\d+)\.txt$")

POTENTIAL_RE = re.compile(r"^ПОТЕНЦИАЛ\s*#(\d+)")
PLACE_RE = re.compile(r"^МЕСТО\s*#(\d+)")
SUMMARY_EQ_RE = re.compile(r"^Уравнение\s*:\s*(.+)$")
PAIR_RE = re.compile(r"^(\S[^=]*?)\s*=\s*(.+)$")
KEY_ALIASES = {"λ": "lambda", "a0,...": "a0"}

MDL_COLS = ("Comp_Score", "k_nodes", "Katz", "Fisher")

# «ключ в checkpoint.json» -> «имя колонки»
CKPT_MAP = {
    "eq_str": "equation",
    "hubble_expr": "eq_name",
    "chi2": "chi2",
    "ns": "ns",
    "r": "r",
    "dof": "dof",
    "bic": "BIC",
    "k": "k",
    "lambda": "lambda",
    "n": "n",
    "phi_E": "phi_E",
    "phi_I": "phi_I",
    "log_As": "log_As",
    "running_ns": "running_ns",
    "running_nt": "running_nt",
    "epsilon_I": "epsilon_I",
    "delta_I": "delta_I",
    "f_inf": "f_inf",
    "overfit": "overfit",
}


def clean_name(name: str) -> str:
    """'core_1' -> '1'; остальные имена не трогает."""
    return name[len("core_"):] if name.startswith("core_") else name


def normalize_eq(s: str) -> str:
    """'x/(a0 + x)' -> 'x/(a0+x)' — сравнение уравнений без пробелов."""
    return re.sub(r"\s+", "", s or "")


# ---------- парсеры ----------
def parse_checkpoint(path: Path):
    """checkpoint.json -> {индекс потенциала: словарь метрик}"""
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for key, val in data.items():
        if not key.lstrip("-").isdigit() or not isinstance(val, dict):
            continue
        rec = {}
        for src, dst in CKPT_MAP.items():
            v = val.get(src)
            if v is None:
                continue
            if isinstance(v, bool):
                rec[dst] = str(v)
            elif isinstance(v, (int, float)):
                rec[dst] = float(v)
            else:
                rec[dst] = str(v)
        hp = val.get("hubble_params")
        if hp is not None:
            rec["a0"] = "; ".join(f"{x:g}" for x in hp) if hp else ""
        out[int(key)] = rec
    return out


def parse_fttemps_file(path: Path):
    """fttemps_eqN.txt -> (уравнение из шапки, список попыток)"""
    text = path.read_text(encoding="utf-8", errors="replace")
    equation, records = "", []
    for line in text.splitlines():
        s = line.strip()
        m = FT_HEADER_EQ_RE.match(s)
        if m:
            equation = m.group(1).strip()
            continue
        m = ATTEMPT_RE.search(s)
        if m:
            records.append({
                "attempt": int(m.group(1)),
                "chi2": float(m.group(2)),
                "ns": float(m.group(3)),
                "r": float(m.group(4)),
            })
    return equation, records


def parse_blocks_generic(text: str, block_re):
    """Блоки по якорю ('ПОТЕНЦИАЛ #N' / 'МЕСТО #N') -> {номер_якоря: {ключ: значение}}."""
    out, current_idx, current = {}, None, {}

    def flush():
        nonlocal current
        if current_idx is not None and current:
            out[current_idx] = dict(current)
        current = {}

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or set(s) <= {"="}:
            continue
        m = block_re.match(s)
        if m:
            flush()
            current_idx = int(m.group(1))
            continue
        if current_idx is None:
            continue
        m = SUMMARY_EQ_RE.match(s)
        if m:
            current["eq_name"] = m.group(1).strip()
            continue
        m = PAIR_RE.match(s)
        if m:
            key = KEY_ALIASES.get(m.group(1).strip(), m.group(1).strip())
            val = m.group(2).strip()
            if key in ("k, dof", "k,dof"):
                parts = [p.strip() for p in val.split(",")]
                if len(parts) == 2:
                    current.setdefault("k", float(parts[0]))
                    current.setdefault("dof", float(parts[1]))
                continue
            try:
                current.setdefault(key, float(val))
            except ValueError:
                current.setdefault(key, val)
    flush()
    return out


def parse_mdl_file(path: Path):
    """MDL-сводка -> {нормализованное уравнение: метрики}.
    Ключ — строка уравнения после 'Уравнение :', НЕ номер места:
    'МЕСТО #3' — это позиция в рейтинге, а не потенциал #2."""
    blocks = parse_blocks_generic(
        path.read_text(encoding="utf-8", errors="replace"), PLACE_RE)
    out = {}
    for blk in blocks.values():
        eq = blk.pop("eq_name", "")
        metrics = {k: blk[k] for k in MDL_COLS if k in blk}
        if not eq or not metrics:
            continue
        out.setdefault(normalize_eq(eq), metrics)
        if eq.startswith("Eq_"):
            out.setdefault(eq, metrics)
    return out


def latest_file(run_dir: Path, prefix: str):
    files = sorted(run_dir.glob(prefix + "*.txt"))
    return files[-1] if files else None


def load_sources(run_dir: Path):
    """Собирает все источники метрик прогона."""
    ckpt_path = run_dir / "checkpoint.json"
    ckpt = parse_checkpoint(ckpt_path) if ckpt_path.exists() else {}

    pot = katz = no_katz = {}
    # обычная сводка: любые summary_*.txt, кроме summary_MDL_*
    pot_files = sorted(f for f in run_dir.glob("summary_*.txt")
                       if not f.name.startswith("summary_MDL"))
    if pot_files:
        pot = parse_blocks_generic(
            pot_files[-1].read_text(encoding="utf-8", errors="replace"),
            POTENTIAL_RE)

    # Ищем MDL сначала в папке батча, потом в родительской папке (core_5)
    kf = latest_file(run_dir, "summary_MDL_katz_")
    if kf is None:
        kf = latest_file(run_dir.parent, "summary_MDL_katz_")
    
    if kf is not None:
        katz = parse_mdl_file(kf)
        
    nkf = latest_file(run_dir, "summary_MDL_no_katz_")
    if nkf is None:
        nkf = latest_file(run_dir.parent, "summary_MDL_no_katz_")
        
    if nkf is not None:
        no_katz = parse_mdl_file(nkf)
        
    return ckpt, pot, katz, no_katz


# ---------- запись ----------
def write_csv(out_path: Path, records):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, delimiter=";",
                                extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)


def main():
    parser = argparse.ArgumentParser(
        description="Обходит result_jax_v2 (checkpoint + fttemps + сводки) "
                    "и складирует CSV в result_csv"
    )
    parser.add_argument("--root", type=Path, default=None,
                        help="Корневая папка с результатами (по умолчанию result_jax_v2)")
    parser.add_argument("--out", type=Path, default=None,
                        help="Папка для CSV (по умолчанию result_csv)")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    root = args.root if args.root is not None else script_dir / "result_jax_v2"
    out_root = args.out if args.out is not None else script_dir / "result_csv"

    if not root.exists():
        print(f"Не найдена корневая папка: {root.resolve()}")
        return

    anchors = (list(root.rglob("fttemps_eq*.txt"))
               + list(root.rglob("checkpoint.json")))
    run_dirs = sorted(set(p.parent for p in anchors))
    if not run_dirs:
        print("Не найдено ни fttemps_eq*.txt, ни checkpoint.json")
        return

    by_basis = {}
    for run_dir in run_dirs:
        run_name = clean_name(run_dir.name)
        complexity = clean_name(run_dir.parent.name)
        basis = clean_name(run_dir.parent.parent.name)

        print(f"\n--- {basis}/{complexity}/{run_name} ---")

        ckpt, pot, katz, no_katz = load_sources(run_dir)

        if not ckpt:
            print("  !! checkpoint.json: записей о потенциалах нет "
                  "или файл отсутствует — параметры уравнений будут пустыми")
        if not pot:
            print("  !! сводка ПОТЕНЦИАЛ: не найдена — резервных метрик нет")
        if not katz:
            print("  !! summary_MDL_katz: не найдена — Comp_Score/Katz/Fisher будут пустыми")
        if not no_katz:
            print("  !! summary_MDL_no_katz: не найдена — Comp_Score_2 будет пустым")

        idxs = set(ckpt) | set(pot)
        ft_files = {}
        for f in sorted(run_dir.glob("fttemps_eq*.txt")):
            fm = FTTEMPS_RE.match(f.name)
            if fm:
                idx = int(fm.group(1))
                ft_files[idx] = f
                idxs.add(idx)

        records = []
        for idx in sorted(idxs):
            base = dict(ckpt.get(idx, {}))
            for key, val in pot.get(idx, {}).items():
                base.setdefault(key, val)

            # строка уравнения нужна ДО сшивки MDL: из checkpoint или шапки fttemps
            if idx in ft_files:
                header_eq, _ = parse_fttemps_file(ft_files[idx])
                if header_eq:
                    base.setdefault("equation", header_eq)

            # --- MDL-метрики: сшивка по строке уравнения ---
            eq_key = normalize_eq(base.get("equation", ""))
            if eq_key and eq_key in katz:
                for key in MDL_COLS:
                    if key in katz[eq_key]:
                        base[key] = katz[eq_key][key]
                st_katz, note_katz = "ok", "MDL katz: есть"
            elif katz:
                if eq_key:
                    st_katz, note_katz = ("нет в сводке (вне топа)",
                                          "MDL katz: уравнения НЕТ в списке мест (вне топа)")
                else:
                    st_katz, note_katz = ("нет уравнения для поиска",
                                          "MDL katz: у строки нет строки уравнения — не с чем сверять")
            else:
                st_katz, note_katz = "файла нет", "MDL katz: файл не найден"

            if eq_key and eq_key in no_katz:
                base["Comp_Score_2"] = no_katz[eq_key]["Comp_Score"]
                st_nokatz, note_nokatz = "ok", "MDL no_katz: есть"
            elif no_katz:
                if eq_key:
                    st_nokatz, note_nokatz = ("нет в сводке (вне топа)",
                                              "MDL no_katz: уравнения НЕТ в списке мест (вне топа)")
                else:
                    st_nokatz, note_nokatz = ("нет уравнения для поиска",
                                              "MDL no_katz: у строки нет строки уравнения")
            else:
                st_nokatz, note_nokatz = "файла нет", "MDL no_katz: файл не найден"

            base.setdefault("eq_name", f"Eq_{idx}")

            # --- статусы: по колонке на источник, подробности в консоль ---
            if idx in ckpt:
                st_ckpt, note_ckpt = "ok", "checkpoint: есть"
            elif idx in pot:
                st_ckpt, note_ckpt = ("нет в checkpoint.json (метрики из сводки)",
                                      "checkpoint: записи НЕТ в checkpoint.json, "
                                      "метрики взяты из сводки")
            else:
                st_ckpt, note_ckpt = ("нет в checkpoint.json",
                                      "checkpoint: записи НЕТ в checkpoint.json, "
                                      "в сводке тоже нет — параметры будут пустыми")

            base["status_ckpt"] = st_ckpt
            base["status_katz"] = st_katz
            base["status_nokatz"] = st_nokatz

            note_parts = [note_ckpt, note_katz, note_nokatz]

            if idx in ft_files:
                f = ft_files[idx]
                equation, attempts = parse_fttemps_file(f)
                if equation:
                    base.setdefault("equation", equation)
                base["status_fttemps"] = str(len(attempts))
                note_parts.append(f"fttemps: {len(attempts)} попыток")

                # chi2/ns/r есть по каждой попытке — сводочные значения убираем,
                # чтобы не было дублей
                for key in ("chi2", "ns", "r"):
                    base.pop(key, None)

                for att in sorted(attempts, key=lambda a: a["attempt"]):
                    records.append({**base, "file": f.name, **att})
            else:
                # chi2/ns/r из checkpoint.json остаются — попыток нет, пусть будут
                base["status_fttemps"] = "файла нет"
                note_parts.append("fttemps: файла нет — попытки не записаны")
                records.append({**base, "file": "", "attempt": ""})

            print(f"  #{idx}: " + "; ".join(note_parts))

        full = [{"basis": basis, "complexity": complexity, "run": run_name, **rec}
                for rec in records]
        write_csv(out_root / basis / complexity / run_name / "fttemps_parsed.csv", full)
        by_basis.setdefault(basis, []).extend(full)

    for basis, records in by_basis.items():
        write_csv(out_root / basis / "fttemps_all.csv", records)
        print(f"Базис '{basis}': {len(records)} записей -> "
              f"{out_root / basis / 'fttemps_all.csv'}")

    all_records = [rec for records in by_basis.values() for rec in records]
    write_csv(out_root / "fttemps_all.csv", all_records)

    print(f"\nИтого записей: {len(all_records)}")
    print(f"Общий файл: {out_root / 'fttemps_all.csv'}")


if __name__ == "__main__":
    main()
