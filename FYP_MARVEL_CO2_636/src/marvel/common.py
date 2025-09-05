# src/marvel/common.py
# -*- coding: utf-8 -*-
"""
Common utilities for MARVEL preprocessing:
- Read & clean transitions
- Unit normalization to cm^-1
- (Optional) selection-rule / Pauli checks
- Duplicate handling (group-by up/lo)
- Build graph, extract largest connected component (PC)
- Assign level IDs & write network file
- Quick audit (warn-only) for data sanity
"""

from __future__ import annotations
import os
import re
from collections import defaultdict, Counter
from typing import Dict, Iterable, List, Tuple

import numpy as np
import networkx as nx

# ===== Constants =====
C_MHZ_PER_CM1: float = 29979.2458  # MHz per cm^-1
_PUNCT_TAIL = re.compile(r"[,\];:)\]}]+$")


# ===== Unit handling =====
def to_cm1(value: float, unit: str) -> float:
    """Convert a value from given unit to cm^-1."""
    u = unit.strip().lower()
    if u in ("cm-1", "cm^-1", "cm"):
        return float(value)
    if u == "mhz":
        return float(value) / C_MHZ_PER_CM1
    if u == "khz":
        return float(value) / (C_MHZ_PER_CM1 * 1_000)
    raise ValueError(f"Unknown unit {unit}")


def load_unit_mapping(unit_file: str) -> Dict[str, str]:
    """
    Read Segment_*.txt and build a base_tag -> unit mapping.
    - Skips blank/comment lines.
    - Uses first token as tag, second as unit.
    - base_tag is the lowercase prefix before '.' (e.g., 'CDSD.7' -> 'cdsd').
    """
    tag_unit: Dict[str, str] = {}
    with open(unit_file, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            toks = ln.split()
            if len(toks) < 2:
                continue
            raw_tag, unit = toks[0], toks[1]
            base = raw_tag.split(".")[0].lower()
            tag_unit[base] = unit.strip().lower()
    return tag_unit


# ===== Tag parsing helpers =====
def _looks_numeric(tok: str) -> bool:
    """Return True if token looks like a number (accept Fortran 'D' exponent)."""
    try:
        float(tok.replace("D", "E"))
        return True
    except Exception:
        return False


def extract_base_tag(parts: List[str]) -> Tuple[str, str]:
    """
    Extract the source tag robustly from a tokenized transition line:
    - Prefer the rightmost token containing '.' (e.g., 'CDSD.7').
    - Otherwise, fallback to the last token.
    - Strip trailing punctuation, lowercase, and take the prefix before '.'.
    Returns: (base_tag, raw_tag)
    """
    candidate = None
    for tok in reversed(parts):
        t = _PUNCT_TAIL.sub("", tok).strip()
        if "." in t and not _looks_numeric(t):
            candidate = t
            break
    if candidate is None:
        candidate = _PUNCT_TAIL.sub("", parts[-1]).strip()
    base = candidate.split(".")[0].lower() if candidate else ""
    return base, candidate


# ===== Selection rules / Pauli constraint =====
def _parity_bit(p: str) -> int:
    """e -> 0, f -> 1."""
    return 0 if p.lower() == "e" else 1


def obey_selection_rules(parts: List[str], forbid_J0_Q: bool = True) -> bool:
    """
    Check basic CO2 selection rules & Pauli constraint using AFGL labels:
    State layout per line: ... J v1 v2 l2 v3 r p_up  J v1 v2 l2 v3 r p_lo  tag
    - Vibrational: (Δv2 + Δv3) must be odd
    - g/u symmetry: (v3 + l2) parity must flip
    - Rotational: ΔJ ∈ {-1,0,+1}; for ΔJ=0 parity must flip; for ΔJ≠0 parity must be same
      (and optionally forbid J=0 ↔ 0 for Q-branch)
    - Pauli: (J + v3 + l2 + p_bit) is even for both upper & lower states
    """
    try:
        J_up, v1_up, v2_up, l2_up, v3_up, r_up = map(int, parts[3:9])
        p_up = parts[9].lower()
        J_lo, v1_lo, v2_lo, l2_lo, v3_lo, r_lo = map(int, parts[10:16])
        p_lo = parts[16].lower()
    except Exception:
        return False

    # (1) Vibrational parity: Δv2 + Δv3 is odd
    if abs((v2_up - v2_lo) + (v3_up - v3_lo)) % 2 != 1:
        return False

    # (2) g/u symmetry flip via (v3 + l2) parity
    if ((v3_up + l2_up) % 2) == ((v3_lo + l2_lo) % 2):
        return False

    # (3) Rotational ΔJ and e/f coupling
    dJ = J_up - J_lo
    if dJ not in (-1, 0, 1):
        return False
    if dJ != 0 and p_up != p_lo:
        return False
    if dJ == 0:
        if p_up == p_lo:
            return False
        if forbid_J0_Q and (J_up == 0 and J_lo == 0):
            return False

    # (4) Pauli (both states even)
    if (J_up + v3_up + l2_up + _parity_bit(p_up)) % 2 != 0:
        return False
    if (J_lo + v3_lo + l2_lo + _parity_bit(p_lo)) % 2 != 0:
        return False

    return True


# ===== Audit (warn-only) =====
def audit_transitions(
    input_file: str,
    unit_map: Dict[str, str],
    max_freq_cm1: float = 1e5,
) -> Counter:
    """
    Quick audit of a transitions file (already cleaned of comments/blank lines).
    Prints a summary and returns a Counter of issues.
    Does NOT modify data (warn-only).
    """
    stats = Counter()
    seen_pairs = set()

    with open(input_file, encoding="utf-8") as fin:
        for ln_no, ln in enumerate(fin, start=1):
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = ln.split()
            stats["total_lines"] += 1

            # Basic format
            if len(parts) < 18:
                stats["bad_format"] += 1
                continue

            # Numbers
            try:
                freq_raw = float(parts[0].replace("D", "E"))
                orig_unc = float(parts[1].replace("D", "E"))
                marvel_unc = float(parts[2].replace("D", "E"))
            except Exception:
                stats["non_numeric"] += 1
                continue

            # Tag & unit
            base_tag, raw_tag = extract_base_tag(parts)
            if not base_tag or base_tag not in unit_map:
                stats["missing_unit_map"] += 1
                continue
            unit = unit_map[base_tag]

            # Convert to cm^-1
            try:
                freq = to_cm1(freq_raw, unit)
                unc = to_cm1(orig_unc, unit) # NOTE: weight uses parts[1]
            except Exception:
                stats["unit_convert_error"] += 1
                continue

            # Frequency sanity
            if freq < 0:
                stats["negative_freq"] += 1
                continue
            if freq > max_freq_cm1:
                stats["unrealistic_freq"] += 1
                continue

            # Quantum numbers & duplicates
            try:
                up = tuple(parts[3:10])   # (J v1 v2 l2 v3 r p)
                lo = tuple(parts[10:17])  # (J v1 v2 l2 v3 r p)
            except Exception:
                stats["bad_quantum_fields"] += 1
                continue

            if (up, lo) in seen_pairs:
                stats["duplicate_pairs"] += 1
            else:
                seen_pairs.add((up, lo))

            # Rule checks
            try:
                stats["rule_checked"] += 1
                rule_ok = True

                # (vib parity) (Δv2 + Δv3) must be odd
                if abs((int(up[2]) - int(lo[2])) + (int(up[4]) - int(lo[4]))) % 2 != 1:
                    stats["rule_vib_parity"] += 1
                    rule_ok = False

                # g/u alternation via parity of (v3 + l2)
                if ((int(up[4]) + int(up[3])) % 2) == ((int(lo[4]) + int(lo[3])) % 2):
                    stats["rule_g_u"] += 1
                    rule_ok = False

                # rotational ΔJ and e/f coupling
                dJ = int(up[0]) - int(lo[0])
                if dJ not in (-1, 0, 1):
                    stats["rule_dJ_range"] += 1
                    rule_ok = False
                else:
                    p_up = up[6].lower()
                    p_lo = lo[6].lower()
                    if dJ != 0 and p_up != p_lo:
                        stats["rule_parity_rot_offdiag"] += 1
                        rule_ok = False
                    if dJ == 0:
                        if p_up == p_lo:
                            stats["rule_parity_rot_Q_branch"] += 1
                            rule_ok = False
                        if int(up[0]) == 0 and int(lo[0]) == 0:
                            stats["rule_forbid_J0_Q"] += 1
                            rule_ok = False

                # Pauli evenness (both states)
                if (int(up[0]) + int(up[4]) + int(up[3]) + _parity_bit(up[6])) % 2 != 0:
                    stats["rule_pauli_up"] += 1
                    rule_ok = False
                if (int(lo[0]) + int(lo[4]) + int(lo[3]) + _parity_bit(lo[6])) % 2 != 0:
                    stats["rule_pauli_lo"] += 1
                    rule_ok = False

                if rule_ok:
                    stats["rule_all_ok"] += 1

            except Exception:
                stats["rule_check_error"] += 1


    # Summary
    tot = stats["total_lines"]
    def pct(x): return f"{(100.0*x/tot):.3f}%" if tot else "0.000%"
    print("==== Transition Audit Summary ====")
    print(f"Total lines: {tot}")
    for k in [
        "bad_format","non_numeric","missing_unit_map","unit_convert_error",
        "negative_freq","unrealistic_freq","bad_quantum_fields","duplicate_pairs",
        "rule_vib_parity","rule_g_u","rule_dJ_range","rule_parity_rot_offdiag",
        "rule_parity_rot_Q_branch","rule_forbid_J0_Q","rule_pauli_up","rule_pauli_lo",
        "rule_check_error",
    ]:
        if stats.get(k, 0):
            print(f"{k:>28}: {stats[k]:6d}  ({pct(stats[k])})")
        # Always show rules checked & pass counts
    checked = stats.get("rule_checked", 0)
    passed  = stats.get("rule_all_ok", 0)
    ratio = (100.0 * passed / checked) if checked else 0.0
    print(f"{'rules_checked (valid QNs)':>28}: {checked:6d}")
    print(f"{'rules_all_passed':>28}: {passed:6d}  ({ratio:.3f}% of checked)")
    if checked and passed == checked:
        print("✅ All records that reached rule checking passed selection rules and Pauli constraints.")
    print("==================================")       
    return stats


# ===== Reading & grouping =====
def read_transitions(
    input_file: str,
    unit_map: Dict[str, str],
    apply_phys_filter: bool = False,
    max_freq_cm1: float = 1e5,
) -> List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]]:
    """
    Read a transitions file and return RAW edges:
    [(up_tuple, lo_tuple, freq_cm1, unc_cm1, base_tag), ...]
    - Skips blank/comment lines and malformed lines
    - Converts units to cm^-1 using unit_map
    - Optionally applies selection-rule/Pauli checks
    """
    raw_edges: List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]] = []
    with open(input_file, encoding="utf-8") as fin:
        for ln in fin:
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = ln.split()
            if len(parts) < 18:
                continue

            # Optionally apply physical filters
            if apply_phys_filter and not obey_selection_rules(parts):
                continue

            # Parse numbers
            try:
                freq_raw = float(parts[0].replace("D", "E"))
                orig_unc = float(parts[1].replace("D", "E"))
                marvel_unc = float(parts[2].replace("D", "E"))
            except Exception:
                continue

            # Tag & unit
            base_tag, _raw_tag = extract_base_tag(parts)
            if base_tag not in unit_map:
                continue
            unit = unit_map[base_tag]

            # Convert to cm^-1
            try:
                freq = to_cm1(freq_raw, unit)
                unc = to_cm1(orig_unc, unit)
            except Exception:
                continue

            # Frequency sanity
            if freq < 0 or freq > max_freq_cm1:
                continue

            # Quantum tuples
            up = tuple(parts[3:10])   # (J v1 v2 l2 v3 r p)
            lo = tuple(parts[10:17])  # (J v1 v2 l2 v3 r p)

            raw_edges.append((up, lo, float(freq), float(unc), base_tag))
    return raw_edges


def group_transitions(
    raw_edges: Iterable[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]]
) -> Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[Tuple[float, float, str]]]:
    """
    Group raw edges by (up, lo) ordered pair.
    Returns: groups[(up, lo)] = [(freq_cm1, unc_cm1, base_tag), ...]
    """
    groups: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[Tuple[float, float, str]]] = defaultdict(list)
    for up, lo, freq, unc, tag in raw_edges:
        groups[(up, lo)].append((freq, unc, tag))
    return groups


def read_and_group_transitions(
    input_file: str,
    unit_map: Dict[str, str],
    apply_phys_filter: bool = False,
    max_freq_cm1: float = 1e5,
):
    """
    Convenience wrapper: read_transitions(...) + group_transitions(...).
    Returns: (groups, raw_edges)
    """
    raw_edges = read_transitions(
        input_file=input_file,
        unit_map=unit_map,
        apply_phys_filter=apply_phys_filter,
        max_freq_cm1=max_freq_cm1,
    )
    groups = group_transitions(raw_edges)
    return groups, raw_edges


# ===== Dedup & principal component extraction =====
def write_dedup(
    groups: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[Tuple[float, float, str]]],
    out_file: str,
) -> None:
    """
    Write a de-duplicated transitions file by weighted averaging duplicates:
    For each (up, lo): f_bar = sum(w f)/sum(w),  unc_bar = sqrt(1/sum(w)),  w=1/σ^2
    """
    with open(out_file, "w", encoding="utf-8") as f:
        for (up, lo), vals in groups.items():
            freqs = np.array([v[0] for v in vals], dtype=float)
            uncs = np.array([v[1] for v in vals], dtype=float)
            tags = [v[2] for v in vals]
            w = 1.0 / (uncs**2 + 0.0)
            f_bar = float(np.sum(w * freqs) / np.sum(w))
            unc_bar = float(np.sqrt(1.0 / np.sum(w)))
            rep_tag = tags[int(np.argmin(uncs))]
            f.write(
                f"{f_bar:11.8f} {unc_bar:9.7f} "
                + " ".join(up) + " "
                + " ".join(lo) + " "
                + rep_tag + "\n"
            )


def extract_largest_pc_and_save(
    dedup_file: str,
    out_pruned: str,
    out_raw_pc: str,
    raw_edges: Iterable[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]],
) -> Tuple[
    List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]],
    List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]],
    Dict[str, int]
]:
    """
    Build an undirected graph from unique (up, lo) pairs in `dedup_file`,
    extract the largest connected component (PC), and:
      - write all RAW edges belonging to PC into `out_raw_pc`
      - write unique, pruned edges (from dedup_file) into `out_pruned`
    Returns:
      unique_pc edge list [(up, lo, freq, unc, tag), ...],
      stats dict: {'pc_unique_trs', 'pc_raw_trs', 'pc_num_els'}
    """
    # Build graph from de-duplicated pairs
    G = nx.Graph()
    with open(dedup_file, encoding="utf-8") as fin:
        for ln in fin:
            parts = ln.split()
            if len(parts) < 17:
                continue
            up = tuple(parts[2:9])
            lo = tuple(parts[9:16])
            G.add_edge(up, lo)

    largest_cc = max(nx.connected_components(G), key=len)

    # Unique PC list (from dedup_file)
    unique_pc: List[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]] = []
    with open(dedup_file, encoding="utf-8") as fin:
        for ln in fin:
            parts = ln.split()
            if len(parts) < 17:
                continue
            up = tuple(parts[2:9])
            lo = tuple(parts[9:16])
            tag = parts[16]
            if up in largest_cc and lo in largest_cc:
                unique_pc.append((up, lo, float(parts[0]), float(parts[1]), tag))

    # Count RAW PC transitions
    pc_raw_count = 0
    raw_pc_edges = []
    with open(out_raw_pc, "w", encoding="utf-8") as f:
        for up, lo, freq, unc, tag in raw_edges:
            if up in largest_cc and lo in largest_cc:
                pc_raw_count += 1
                f.write(
                    f"{freq:11.8f} {unc:9.7f} "
                    + " ".join(up) + " "
                    + " ".join(lo) + f" {tag}\n"
                )
                raw_pc_edges.append((up, lo, float(freq), float(unc), tag))

    # Write pruned unique PC
    with open(out_pruned, "w", encoding="utf-8") as f:
        for up, lo, freq, unc, tag in unique_pc:
            f.write(
                f"{freq:11.8f} {unc:9.7f} "
                + " ".join(up) + " "
                + " ".join(lo) + f" {tag}\n"
            )

    stats = {
        "pc_unique_trs": len(unique_pc),     
        "pc_raw_trs": pc_raw_count,          
        "pc_num_els": len(largest_cc),      
    }
    return unique_pc, raw_pc_edges, stats



# ===== Level-ID mapping & network file =====
def assign_level_ids(
    edge_list: Iterable[Tuple[Tuple[str, ...], Tuple[str, ...], float, float, str]],
    out_file: str,
) -> str:
    """
    Assign a contiguous integer ID to each distinct level (state tuple),
    then write the network file:
        u v freq_cm-1 unc_cm-1 tag
      followed by the Level-ID map as commented lines.
    Returns: out_file
    """
    level_id: Dict[Tuple[str, ...], int] = {}
    edges_ided: List[Tuple[int, int, float, float, str]] = []
    nxt = 0

    for up, lo, freq, unc, tag in edge_list:
        for st in (up, lo):
            if st not in level_id:
                level_id[st] = nxt
                nxt += 1
        u, v = level_id[up], level_id[lo]
        edges_ided.append((u, v, float(freq), float(unc), tag))

    with open(out_file, "w", encoding="utf-8") as f:
        for u, v, freq, unc, tag in edges_ided:
            f.write(f"{u} {v} {freq:.10f} {unc:.7f} {tag}\n")
        f.write("\n# ==== LEVEL ID MAP ====\n")
        inv = {v: k for k, v in level_id.items()}
        for lid in sorted(inv):
            q = " ".join(map(str, inv[lid]))
            f.write(f"# {lid} {q}\n")
    return out_file


def load_level_id_map(network_file: str) -> Dict[int, Tuple]:
    """
    Parse the Level-ID map from a network file produced by assign_level_ids().
    Returns: {level_id: (J, v1, v2, l2, v3, r, p)}
    """
    level_map: Dict[int, Tuple] = {}
    reading = False
    with open(network_file, encoding="utf-8") as f:
        for L in f:
            if L.startswith("# ==== LEVEL ID MAP"):
                reading = True
                continue
            if reading and L.startswith("#"):
                parts = L.strip("# \n").split()
                lid = int(parts[0])
                q = tuple(int(x) if i < 6 else x for i, x in enumerate(parts[1:8]))
                level_map[lid] = q
    return level_map

# ===== Beat-frequency (lines starting with '#') =====
from dataclasses import dataclass
from typing import NamedTuple

@dataclass
class BeatEntry:
    up_a: tuple        # (J v1 v2 l2 v3 r p) for level a (upper of first transition)
    lo_b: tuple        # level b (lower of first transition)
    up_c: tuple        # level c (upper of second transition)
    lo_d: tuple        # level d (lower of second transition)
    beat_cm1: float    # ((a - b) - (c - d)) in cm^-1 (already converted)
    unc_cm1: float     # uncertainty (same line, converted to cm^-1)
    base_tag: str      # normalized source tag prefix (e.g., 'cdsd')

def parse_beat_frequencies(input_file: str, unit_map: Dict[str, str]) -> List[BeatEntry]:
    """
    Parse lines that START WITH '#' as beat-frequency constraints.
    Expected flexible layout (example):
      # -11156.4  0.8  0.8   a(7 tokens)  b(7)  c(7)  d(7)  80Siemen.1
    - 第1个数字：beat 值 = (a-b) - (c-d)
    - 第2个数字：该 beat 的原始不确定度（用于权重）
    - 第3个数字如果存在（如 0.8），忽略；一些来源会放“MARVEL 不确定度”，我们不用于建权
    - 末尾 token（含 '.' 而非数）作为原始 tag，据此查 unit_map 并做单位换算
    - 四组量子数各 7 个字段：(J v1 v2 l2 v3 r p)
    返回 List[BeatEntry]，不与普通转移混在一起
    """
    beats: List[BeatEntry] = []
    with open(input_file, encoding="utf-8") as fin:
        for ln in fin:
            if not ln.lstrip().startswith("#"):
                continue
            # 去掉开头的 '#'
            body = ln.lstrip()[1:].strip()
            if not body:
                continue
            parts = body.split()
            if len(parts) < 1 + 1 + 28 + 1:  # beat + unc + 4*7 qns + tag
                # 不足以构成一条完整 beat 约束
                continue

            # 找 tag（右侧带点且非数字的 token）
            base_tag, raw_tag = extract_base_tag(parts)
            if not base_tag or base_tag not in unit_map:
                # 没法确定单位，跳过
                continue
            unit = unit_map[base_tag]

            # 假设最后一个 token 是 tag，本行的“数据区”是 parts_no_tag
            # 为了更稳健，若 raw_tag 不在末尾，也仍按“去掉最后一个 token”处理
            parts_no_tag = parts[:-1]

            # 读取数字：beat 值与其不确定度；第三个可能出现，忽略
            try:
                beat_raw = float(parts_no_tag[0].replace("D", "E"))
                unc_raw  = float(parts_no_tag[1].replace("D", "E"))
            except Exception:
                continue

            # 剩余字段应是 28 或 29（有时会多一个“marvel_unc”数字）
            rest = parts_no_tag[2:]
            # 如果首个是数字且总数为 29，则丢弃这个“多出来的数字”
            if len(rest) == 29:
                try:
                    _tmp = float(rest[0].replace("D", "E"))
                    rest = rest[1:]
                except Exception:
                    pass  # 不是数字就按 28 继续

            if len(rest) != 28:
                continue  # 不是整齐的 4×7

            # 切成四个 7 元组
            a = tuple(rest[0:7])
            b = tuple(rest[7:14])
            c = tuple(rest[14:21])
            d = tuple(rest[21:28])

            # 单位换算到 cm^-1（和值与不确定度都按相同单位转换）
            try:
                beat_cm1 = to_cm1(beat_raw, unit)
                unc_cm1  = to_cm1(unc_raw,  unit)
            except Exception:
                continue

            beats.append(BeatEntry(
                up_a=a, lo_b=b, up_c=c, lo_d=d,
                beat_cm1=float(beat_cm1),
                unc_cm1=float(unc_cm1),
                base_tag=base_tag,
            ))
    return beats

__all__ = [
    "C_MHZ_PER_CM1",
    "to_cm1",
    "load_unit_mapping",
    "extract_base_tag",
    "obey_selection_rules",
    "audit_transitions",
    "read_transitions",
    "group_transitions",
    "read_and_group_transitions",
    "write_dedup",
    "extract_largest_pc_and_save",
    "assign_level_ids",
    "load_level_id_map",
    "parse_beat_frequencies",
]

# ===== Optional: default paths for quick runs =====
DEFAULT_INPUT_PATH = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/636_transitions.txt"
DEFAULT_UNIT_FILE  = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/data/raw/Segment_363.txt"
DEFAULT_OUTDIR     = "/Users/juyuxin/Desktop/FYP_MARVEL_CO2_636/output/marvel"

def convert_to_cm1_only(input_path: str, unit_file: str, output_path: str) -> None:
    """
    Make a cm^-1-only copy of the transitions file.
    - Skips blank/comment lines.
    - Converts the first two numbers (freq, unc) to cm^-1 based on tag→unit.
    - Keeps columns 3..16 unchanged, writes normalized base_tag at the end.
    """
    umap = load_unit_mapping(unit_file)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    skipped = 0
    with open(input_path, encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for ln in fin:
            if not ln.strip() or ln.lstrip().startswith("#"):
                continue
            parts = ln.split()
            if len(parts) < 3:
                skipped += 1
                continue
            try:
                f_raw = float(parts[0].replace("D", "E"))
                u_raw = float(parts[1].replace("D", "E"))
            except Exception:
                skipped += 1
                continue
            base, _ = extract_base_tag(parts)
            if base not in umap:
                skipped += 1
                continue
            unit = umap[base]
            try:
                f_cm1 = to_cm1(f_raw, unit)
                u_cm1 = to_cm1(u_raw, unit)
            except Exception:
                skipped += 1
                continue
            middle = " ".join(parts[2:17]) if len(parts) > 2 else ""
            fout.write(f"{f_cm1:.8f} {u_cm1:.7f} " + (middle + " " if middle else "") + "cm\n")
    print(f"✅ Wrote cm^-1 file: {output_path}  (skipped {skipped} lines)")

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="MARVEL preprocessing helpers (from common.py)")
    sub = ap.add_subparsers(dest="cmd", required=False)

    # Subcommand: prep  (audit + read/group + dedup + PC + network + keep-duplicates)
    ap_prep = sub.add_parser("prep", help="Audit and build network (dedup + principal component).")
    ap_prep.add_argument("--input",    default=DEFAULT_INPUT_PATH, help="transitions file (raw or cm^-1)")
    ap_prep.add_argument("--unit_map", default=DEFAULT_UNIT_FILE,  help="Segment_*.txt")
    ap_prep.add_argument("--outdir",   default=DEFAULT_OUTDIR,     help="output directory")
    ap_prep.add_argument("--apply-phys-filter", action="store_true",
                         help="apply selection rules / Pauli checks during read()")
    ap_prep.add_argument("--keep-duplicates", action="store_true",
    help="Build network from raw PC (keep all duplicate (up,lo) measurements).")

    # Subcommand: cm1  (just make a cm^-1 copy)
    ap_cm1 = sub.add_parser("cm1", help="Convert to a cm^-1-only copy (no graph building).")
    ap_cm1.add_argument("--input",    default=DEFAULT_INPUT_PATH)
    ap_cm1.add_argument("--unit_map", default=DEFAULT_UNIT_FILE)
    ap_cm1.add_argument("--output",   default=os.path.join(DEFAULT_OUTDIR, "636_transitions_cm1.txt"))
    
    
    # If no subcommand is given, default to 'prep' with defaults
    args = ap.parse_args()
    cmd = args.cmd or "prep"

    if cmd == "cm1":
        convert_to_cm1_only(args.input, args.unit_map, args.output)
    else:
        os.makedirs(args.outdir, exist_ok=True)
        unit_map = load_unit_mapping(args.unit_map)

        # 0) Always export a cm^-1 copy first
        base = os.path.splitext(os.path.basename(args.input))[0]
        cm1_out = os.path.join(args.outdir, f"{base}_cm1.txt")
        convert_to_cm1_only(args.input, args.unit_map, cm1_out)

        # 1) Audit (get total non-comment lines, basic stats)
        stats = audit_transitions(args.input, unit_map)
        total_noncomment = stats.get("total_lines", 0)

        # 2) Read + group (RAW count before dedup = len(raw_edges))
        groups, raw_edges = read_and_group_transitions(
        input_file=args.input,
        unit_map=unit_map,
        apply_phys_filter=getattr(args, "apply_phys_filter", False),
        )
        raw_total = len(raw_edges)
        dedup_unique = len(groups)

        # 3) Write de-duplicated file
        dedup  = os.path.join(args.outdir, f"{base}_dedup.txt")
        write_dedup(groups, dedup)

        # 4) Extract principal component (PC) + write files, collect stats
        pruned = os.path.join(args.outdir, f"{base}_dedup_pruned.txt")
        raw_pc = os.path.join(args.outdir, f"{base}_raw_pc.txt")
        unique_pc, raw_pc_edges, pc_stats = extract_largest_pc_and_save(dedup, pruned, raw_pc, raw_edges)
        
        edge_list_for_network = raw_pc_edges if getattr(args, "keep_duplicates", False) else unique_pc
        net_name = f"{base}_network_raw.txt" if getattr(args, "keep_duplicates", False) else f"{base}_network.txt"
        network = assign_level_ids(edge_list_for_network, os.path.join(args.outdir, net_name))
    
        mode_str = "RAW-PC (kept duplicates)" if getattr(args, "keep_duplicates", False) else "deduplicated PC"
        # 6) Print line-count summary
        print("\n==== Line Count Summary ====")
        print(f"Input (non-comment) lines:         {total_noncomment}")
        print(f"Read RAW transitions:               {raw_total}")
        print(f"Unique pairs after dedup:           {dedup_unique}")
        print(f"PC raw transitions (no dedup):      {pc_stats['pc_raw_trs']}")
        print(f"PC unique transitions (dedup):      {pc_stats['pc_unique_trs']}")
        print(f"PC number of ELs (levels):          {pc_stats['pc_num_els']}")
        print("Mode:", mode_str)
        print("==================================\n")

        print("✅ Preprocessing finished.")
        print("   cm1:         ", cm1_out)
        print("   dedup:       ", dedup)
        print("   pruned PC:   ", pruned)
        print("   raw PC:      ", raw_pc)
        print("   network:     ", network, f"   [{mode_str}]")

