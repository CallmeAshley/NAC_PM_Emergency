# main.py
import os
import json
import traceback
import random
from typing import List, Tuple, Dict, Any, Optional
from time import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from build_prompt import build_Severe_prompt, build_OVS_prompt
from gpt_client import ask_gpt5

# =========================
# 🔧 실행 옵션
# =========================
DATA_DIR = "/mnt/c/Users/Flitto/Documents/NAC/MTPE_OVS/data"
OUTPUT_DIR = "/mnt/c/Users/Flitto/Documents/NAC/MTPE_OVS/data/output"
MODEL_NAME = "gpt-5"

# 랜덤 샘플링 옵션
Random_ON: bool = False
SEED: int = 111
File_NUM = 50
TARGET_RANDOM_FOLDER = "MTPE_TR_Apple_ko_KR-en_US_20752_ADD_mt_250821_report_input"

# 요금 (per 1M tokens)
RATE_INPUT_PER_M = float(os.getenv("OPENAI_RATE_INPUT_PER_M", 1.25))
RATE_CACHED_PER_M = float(os.getenv("OPENAI_RATE_CACHED_PER_M", 0.125))
RATE_OUTPUT_PER_M = float(os.getenv("OPENAI_RATE_OUTPUT_PER_M", 10.00))
RATE_INPUT = RATE_INPUT_PER_M / 1_000_000.0
RATE_CACHED = RATE_CACHED_PER_M / 1_000_000.0
RATE_OUTPUT = RATE_OUTPUT_PER_M / 1_000_000.0

# 동시 실행 설정
FILE_MAX_WORKERS = int(os.getenv("FILE_MAX_WORKERS", "8"))  # 폴더 내 파일 동시 처리 개수(권장 6~12)
PER_FILE_PARALLEL = True  # 파일 내부에서 Severe/OVS 동시 호출

# =========================
# 🧰 유틸
# =========================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def list_subfolders(path: str) -> List[str]:
    return sorted(
        [os.path.join(path, d) for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    )

def list_json_files(path: str) -> List[str]:
    return sorted(
        [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".json")]
    )

def sample_files(files: List[str], k: int, seed: int) -> List[str]:
    if len(files) <= k:
        return files
    rnd = random.Random(seed)
    return rnd.sample(files, k)

def read_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_usage_tokens(usage: Dict[str, Any]) -> Tuple[int, int, int]:
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    cached_tokens = 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached_tokens = int(details.get("cached_tokens", 0) or 0)
    input_tokens = max(prompt_tokens - cached_tokens, 0)
    return input_tokens, cached_tokens, completion_tokens

def compute_cost(input_toks: int, cached_toks: int, output_toks: int) -> float:
    return input_toks * RATE_INPUT + cached_toks * RATE_CACHED + output_toks * RATE_OUTPUT

def log_failure(errors_path: str, msg: str) -> None:
    with open(errors_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

def safe_preview(value: Any, limit: int = 200) -> str:
    try:
        s = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    except Exception:
        s = str(value)
    s = s.replace("\n", "\\n").replace("\r", "\\r")
    return s[:limit]

def try_parse_json_object(reply: Any) -> Optional[Dict[str, Any]]:
    if isinstance(reply, dict):
        return reply
    if isinstance(reply, str):
        s = reply.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return None
    return None

def save_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

# =========================
# 🚀 처리 로직
# =========================
def _call_severe(origin: str, mt1: str, model: str):
    msgs = build_Severe_prompt(origin, mt1)
    return ask_gpt5(msgs, model=model, expect_json=True)

def _call_ovs(origin: str, mt1: str, model: str):
    msgs = build_OVS_prompt(origin, mt1)
    return ask_gpt5(msgs, model=model, expect_json=True)

def process_json_file(file_path: str, per_json_dir: str) -> Tuple[str, str, str, Dict[str, int], float, bool, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    (sid, origin, free_text, token_breakdown, cost, success,
     severe_log_entry, ovs_log_entry, non_schema_flags)
    """
    try:
        data = read_json(file_path)
        sid_raw = str(data.get("sid", "")).strip()
        file_stem = os.path.splitext(os.path.basename(file_path))[0]
        sid = sid_raw if sid_raw else file_stem

        origin = str(data.get("origin", "")).strip()
        mt1 = str(data.get("mt1", "")).strip()

        # === 1) Severe & OVS 동시 실행 ===
        if PER_FILE_PARALLEL:
            with ThreadPoolExecutor(max_workers=2) as ex:
                f1 = ex.submit(_call_severe, origin, mt1, MODEL_NAME)
                f2 = ex.submit(_call_ovs, origin, mt1, MODEL_NAME)
                reply1, usage1 = f1.result()
                reply2, usage2 = f2.result()
        else:
            reply1, usage1 = _call_severe(origin, mt1, MODEL_NAME)
            reply2, usage2 = _call_ovs(origin, mt1, MODEL_NAME)

        # === Severe 정리 ===
        severe_obj = try_parse_json_object(reply1)
        severe_flag = False
        severe_log_entry: Dict[str, Any] = {"sid": sid, "severe": None, "confidence": None, "notes": None}
        step1_non_schema: Optional[Dict[str, Any]] = None

        if severe_obj:
            severe_flag = bool(severe_obj.get("severe", False))
            conf = severe_obj.get("confidence", None)
            try:
                conf = float(conf) if conf is not None else None
            except Exception:
                conf = None
            severe_log_entry["confidence"] = conf
            severe_log_entry["notes"] = severe_obj.get("notes")
            severe_log_entry["severe"] = severe_flag
        else:
            step1_non_schema = {
                "sid": sid, "step": 1,
                "reply_type": type(reply1).__name__,
                "preview": safe_preview(reply1)
            }

        # === OVS 정리 ===
        ovs_obj = try_parse_json_object(reply2)
        ovs_flag = False
        ovs_log_entry: Dict[str, Any] = {"sid": sid, "escalated": None, "confidence": None, "notes": None}
        step2_non_schema: Optional[Dict[str, Any]] = None

        if ovs_obj:
            ovs_flag = bool(ovs_obj.get("escalated", False))
            conf2 = ovs_obj.get("confidence", None)
            try:
                conf2 = float(conf2) if conf2 is not None else None
            except Exception:
                conf2 = None
            ovs_log_entry["confidence"] = conf2
            ovs_log_entry["notes"] = ovs_obj.get("notes")
            ovs_log_entry["escalated"] = ovs_flag
        else:
            step2_non_schema = {
                "sid": sid, "step": 2,
                "reply_type": type(reply2).__name__,
                "preview": safe_preview(reply2)
            }

        # free_text
        parts = []
        if severe_flag:
            parts.append("Severe Translation Error")
        if ovs_flag:
            parts.append("OVS")
        free_text = ", ".join(parts)

        # per-JSON 저장
        combined_obj: Dict[str, Any] = {
            "sid": sid,
            "origin": origin,
            "mt1": mt1,
            "severe": (
                {"schema": True, "data": {
                    "severe": severe_log_entry["severe"],
                    "confidence": severe_log_entry["confidence"],
                    "notes": severe_log_entry["notes"],
                }}
                if severe_obj else
                {"schema": False, "reply_type": type(reply1).__name__, "preview": safe_preview(reply1)}
            ),
            "ovs": (
                {"schema": True, "data": {
                    "escalated": ovs_log_entry["escalated"],
                    "confidence": ovs_log_entry["confidence"],
                    "notes": ovs_log_entry["notes"],
                }}
                if ovs_obj else
                {"schema": False, "reply_type": type(reply2).__name__, "preview": safe_preview(reply2)}
            )
        }
        save_json(os.path.join(per_json_dir, f"{sid}.json"), combined_obj)

        # 토큰/비용 집계
        in1, c1, out1 = extract_usage_tokens(usage1)
        in2, c2, out2 = extract_usage_tokens(usage2)
        input_tokens = in1 + in2
        cached_tokens = c1 + c2
        output_tokens = out1 + out2
        total_tokens = input_tokens + cached_tokens + output_tokens
        cost = compute_cost(input_tokens, cached_tokens, output_tokens)

        token_breakdown = {
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
        non_schema_flags = {"step1_non_schema": step1_non_schema, "step2_non_schema": step2_non_schema}

        return sid, origin, free_text, token_breakdown, cost, True, severe_log_entry, ovs_log_entry, non_schema_flags

    except Exception:
        return "", "", "Fail", {
            "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "total_tokens": 0
        }, 0.0, False, {
            "sid": "", "severe": None, "confidence": None, "notes": None
        }, {
            "sid": "", "escalated": None, "confidence": None, "notes": None
        }, {
            "step1_non_schema": None, "step2_non_schema": None
        }

def write_severe_log(log_path: str, folder_name: str, entries: List[Dict[str, Any]]) -> None:
    lines = [f"# Severe Validation Log - Folder: {folder_name}"]
    for e in entries:
        lines.append("-" * 60)
        lines.append(f"sid: {e.get('sid','')}")
        lines.append(f"severe: {e.get('severe')}")
        lines.append(f"confidence: {e.get('confidence')}")
        notes = e.get("notes")
        lines.append(f"notes: {notes if notes is not None else ''}")
    lines.append("-" * 60)
    content = "\n".join(lines) + "\n"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(content)

def write_ovs_log(log_path: str, folder_name: str, entries: List[Dict[str, Any]]) -> None:
    lines = [f"# OVS Escalation Log - Folder: {folder_name}"]
    for e in entries:
        lines.append("-" * 60)
        lines.append(f"sid: {e.get('sid','')}")
        lines.append(f"escalated: {e.get('escalated')}")
        lines.append(f"confidence: {e.get('confidence')}")
        notes = e.get("notes")
        lines.append(f"notes: {notes if notes is not None else ''}")
    lines.append("-" * 60)
    content = "\n".join(lines) + "\n"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(content)

def append_non_schema_log(log_path: str, folder_name: str, entries: List[Dict[str, Any]]) -> None:
    with open(log_path, "a", encoding="utf-8") as f:
        for e in entries:
            f.write("-" * 60 + "\n")
            f.write(f"Folder: {folder_name}\n")
            f.write(f"sid: {e.get('sid','')}\n")
            f.write(f"STEP: {e.get('step')}\n")
            f.write(f"reply_type: {e.get('reply_type')}\n")
            f.write(f"preview: {e.get('preview','')}\n")

def process_folder(folder_path: str, random_on: bool, seed: int) -> Tuple[Dict[str, int], float]:
    folder_name = os.path.basename(folder_path.rstrip("/"))
    json_files = list_json_files(folder_path)

    if random_on:
        json_files = sample_files(json_files, k=File_NUM, seed=seed)

    if not json_files:
        print(f"[SKIP] 빈 폴더: {folder_name}")
        return {"input": 0, "cached": 0, "output": 0, "total": 0}, 0.0

    per_json_dir = os.path.join(OUTPUT_DIR, folder_name)
    ensure_dir(per_json_dir)

    rows: List[Dict[str, Any]] = []
    severe_entries: List[Dict[str, Any]] = []
    ovs_entries: List[Dict[str, Any]] = []
    non_schema_entries: List[Dict[str, Any]] = []

    totals = {"input": 0, "cached": 0, "output": 0, "total": 0}
    total_cost = 0.0

    errors_path = os.path.join(OUTPUT_DIR, "errors.txt")
    non_schema_log_path = os.path.join(OUTPUT_DIR, f"{folder_name}_non_schema_log.txt")

    ss = time()

    # === 폴더 내 파일 병렬 처리 ===
    with ThreadPoolExecutor(max_workers=FILE_MAX_WORKERS) as ex:
        futures = {ex.submit(process_json_file, fp, per_json_dir): fp for fp in json_files}
        for fut in as_completed(futures):
            fp = futures[fut]
            try:
                s = time()
                sid, origin, free_text, tb, cost, success, severe_log_entry, ovs_log_entry, non_schema_flags = fut.result()
                e = time()

                rel_name = f"./{folder_name}/{os.path.basename(fp)}"
                print(f"✅{rel_name} → tokens: total={tb['total_tokens']}")
                print(f"input={tb['input_tokens']}, cached={tb['cached_tokens']}, output={tb['output_tokens']}")
                print(f"cost=${cost:.3f}, time={(e - s):.2f}s")
                print("*****", "-" * 40, "******\n")

                if not success:
                    msg = f"{rel_name}: gpt 호출 실패"
                    print(msg)
                    log_failure(errors_path, msg)

                if non_schema_flags.get("step1_non_schema"):
                    ns = non_schema_flags["step1_non_schema"]
                    print(f"[WARN] sid={ns.get('sid','')} step=1 → non-schema reply detected")
                    non_schema_entries.append(ns)
                if non_schema_flags.get("step2_non_schema"):
                    ns = non_schema_flags["step2_non_schema"]
                    print(f"[WARN] sid={ns.get('sid','')} step=2 → non-schema reply detected")
                    non_schema_entries.append(ns)

                rows.append({"sid": sid, "origin": origin, "free text": free_text})

                if severe_log_entry and (severe_log_entry.get("sid") or sid):
                    if not severe_log_entry.get("sid") and sid:
                        severe_log_entry["sid"] = sid
                    severe_entries.append(severe_log_entry)

                if ovs_log_entry and (ovs_log_entry.get("sid") or sid):
                    if not ovs_log_entry.get("sid") and sid:
                        ovs_log_entry["sid"] = sid
                    ovs_entries.append(ovs_log_entry)

                totals["input"] += tb["input_tokens"]
                totals["cached"] += tb["cached_tokens"]
                totals["output"] += tb["output_tokens"]
                totals["total"] += tb["total_tokens"]
                total_cost += cost

            except Exception as ex_err:
                rel_name = f"./{folder_name}/{os.path.basename(fp)}"
                msg = f"{rel_name}: future error: {ex_err}"
                print(msg)
                log_failure(errors_path, msg)

    # === I/O 저장(메인 스레드) ===
    df = pd.DataFrame(rows, columns=["sid", "origin", "free text"])
    out_path = os.path.join(OUTPUT_DIR, f"{folder_name}.xlsx")
    df.to_excel(out_path, index=False)

    severe_log_path = os.path.join(OUTPUT_DIR, f"{folder_name}_severe_log.txt")
    write_severe_log(severe_log_path, folder_name, severe_entries)

    ovs_log_path = os.path.join(OUTPUT_DIR, f"{folder_name}_ovs_log.txt")
    write_ovs_log(ovs_log_path, folder_name, ovs_entries)

    if non_schema_entries:
        append_non_schema_log(non_schema_log_path, folder_name, non_schema_entries)

    ee = time()

    print(f"\n====== 📊 FOLDER TOTAL: {folder_name} ======")
    print(f"✅ tokens total={totals['total']}")
    print(f"input={totals['input']}, cached={totals['cached']}, output={totals['output']}")
    print(f"cost=${total_cost:.3f}, time={(ee - ss):.2f}s")

    return totals, total_cost

def run_all(data_dir: str, random_on: bool, seed: int) -> None:
    ensure_dir(OUTPUT_DIR)
    subfolders = list_subfolders(data_dir)

    if not subfolders:
        print("[INFO] data/ 하위 폴더가 없습니다.")
        return

    if random_on:
        subfolders = [f for f in subfolders if os.path.basename(f) == TARGET_RANDOM_FOLDER]
        if not subfolders:
            print(f"[INFO] Random_ON=True 이지만 대상 폴더 '{TARGET_RANDOM_FOLDER}' 이(가) 존재하지 않습니다.")
            return

    grand = {"input": 0, "cached": 0, "output": 0, "total": 0}
    grand_cost = 0.0

    for folder in subfolders:
        print(f"\n=== Processing: {os.path.basename(folder)} ===")
        totals, cost = process_folder(folder, random_on, seed)
        grand["input"] += totals["input"]
        grand["cached"] += totals["cached"]
        grand["output"] += totals["output"]
        grand["total"] += totals["total"]
        grand_cost += cost

    print("\n====== 📊 OVERALL TOTAL ======")
    print(f"TOTAL TOKENS: {grand['total']} (input={grand['input']}, cached={grand['cached']}, output={grand['output']})")
    print(f"TOTAL COST: ${grand_cost:.6f}")

if __name__ == "__main__":
    try:
        run_all(DATA_DIR, Random_ON, SEED)
    except Exception as e:
        ensure_dir(OUTPUT_DIR)
        errors_path = os.path.join(OUTPUT_DIR, "errors.txt")
        msg = f"[FATAL] Unhandled error: {e}\n{traceback.format_exc()}"
        print(msg)
        log_failure(errors_path, msg)
