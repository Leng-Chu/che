#!/usr/bin/env python
"""Convert constant-potential VASP OUTCAR trajectories to MACE extxyz files."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from ase import Atoms
from ase.io import write


FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
NELECT_RE = re.compile(r"NELECT\s*=\s*(%s)" % FLOAT_RE)
NUMBER_ELECTRON_RE = re.compile(r"number of electron\s+(%s)" % FLOAT_RE)
FERMI_RE = re.compile(r"E-fermi\s*:\s*(%s)" % FLOAT_RE)
TARGET_MU_RE = re.compile(r"TARGETMU\s*=\s*(%s)" % FLOAT_RE)
TOTEN_RE = re.compile(r"free\s+energy\s+TOTEN\s+=\s*(%s)" % FLOAT_RE)
SIGMA0_RE = re.compile(r"energy without entropy\s+=\s*(%s)\s+energy\(sigma->0\)\s+=\s*(%s)" % (FLOAT_RE, FLOAT_RE))
VRHFIN_RE = re.compile(r"VRHFIN\s*=\s*([A-Za-z][A-Za-z]?)\s*:")
IONS_PER_TYPE_RE = re.compile(r"ions per type\s*=\s*(.*)")


@dataclass
class OutcarHeader:
    symbols: list[str]
    cell: np.ndarray
    neutral_nelect: float
    target_mu: float | None


@dataclass
class FrameRecord:
    atoms: Atoms
    frame_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert CP-VASP OUTCAR files listed in datasource.txt to MACE extxyz files."
    )
    parser.add_argument("--datasource", default="datasource.txt", help="Text file listing source directories.")
    parser.add_argument("--output_dir", default="data/cp_mace_full", help="Output directory for extxyz files.")
    parser.add_argument("--outcar_name", default="OUTCAR", help="OUTCAR filename to search for under each source directory.")
    parser.add_argument("--max_frames_per_outcar", type=int, default=0, help="Evenly sampled frames per OUTCAR. Use <=0 for all frames.")
    parser.add_argument("--write_batch_size", type=int, default=128, help="Number of frames buffered before each extxyz append write.")
    parser.add_argument("--train_fraction", type=float, default=0.9, help="Train split fraction.")
    parser.add_argument("--valid_fraction", type=float, default=0.05, help="Validation split fraction.")
    parser.add_argument("--test_fraction", type=float, default=0.05, help="Test split fraction.")
    parser.add_argument("--sampling", choices=["even", "head"], default="even", help="Frame sampling strategy for each OUTCAR.")
    parser.add_argument("--energy_key", default="REF_energy", help="Energy key written to atoms.info.")
    parser.add_argument("--forces_key", default="REF_forces", help="Forces key written to atoms.arrays.")
    parser.add_argument("--head", default="Default", help="MACE head name.")
    parser.add_argument("--config_type", default="cp_vasp", help="MACE config_type field.")
    return parser.parse_args()


def read_datasource(path: Path) -> list[Path]:
    roots: list[Path] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        roots.append((path.parent / line).resolve())
    return roots


def find_outcars(roots: Iterable[Path], outcar_name: str) -> list[Path]:
    outcars: list[Path] = []
    for root in roots:
        if root.is_file() and root.name == outcar_name:
            outcars.append(root)
        elif root.is_dir():
            outcars.extend(sorted(root.rglob(outcar_name)))
    return sorted(dict.fromkeys(outcars))


def parse_header(path: Path) -> OutcarHeader:
    unique_symbols: list[str] = []
    counts: list[int] | None = None
    cell: np.ndarray | None = None
    neutral_nelect: float | None = None
    target_mu: float | None = None

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        lines = iter(handle)
        for line in lines:
            if target_mu is None:
                match = TARGET_MU_RE.search(line)
                if match:
                    target_mu = float(match.group(1))
            if neutral_nelect is None:
                match = NELECT_RE.search(line)
                if match:
                    neutral_nelect = float(match.group(1))
            match = VRHFIN_RE.search(line)
            if match and match.group(1) not in unique_symbols:
                unique_symbols.append(match.group(1))
            match = IONS_PER_TYPE_RE.search(line)
            if match:
                counts = [int(value) for value in match.group(1).split()]
            if "direct lattice vectors" in line and "reciprocal lattice vectors" in line:
                rows = []
                for _ in range(3):
                    try:
                        parts = next(lines).split()
                    except StopIteration:
                        break
                    if len(parts) >= 3:
                        rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                if len(rows) == 3:
                    cell = np.array(rows, dtype=float)
            if counts is not None and cell is not None and neutral_nelect is not None:
                break

    if counts is None:
        raise ValueError(f"Could not find 'ions per type' in {path}")
    if len(unique_symbols) < len(counts):
        raise ValueError(f"Found symbols {unique_symbols} but ion counts {counts} in {path}")
    if cell is None:
        raise ValueError(f"Could not find lattice vectors in {path}")
    if neutral_nelect is None:
        raise ValueError(f"Could not find NELECT in {path}")

    symbols: list[str] = []
    for symbol, count in zip(unique_symbols, counts):
        symbols.extend([symbol] * count)
    return OutcarHeader(
        symbols=symbols,
        cell=cell,
        neutral_nelect=neutral_nelect,
        target_mu=target_mu,
    )


def count_frames(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith(" POSITION") and "TOTAL-FORCE" in line:
                count += 1
    return count


def selected_indices(frame_count: int, max_frames: int, sampling: str) -> set[int]:
    if frame_count <= 0:
        return set()
    if max_frames <= 0 or max_frames >= frame_count:
        return set(range(1, frame_count + 1))
    if sampling == "head":
        return set(range(1, max_frames + 1))
    return {int(round(value)) for value in np.linspace(1, frame_count, max_frames)}


def make_atoms(
    *,
    header: OutcarHeader,
    positions: np.ndarray,
    forces: np.ndarray,
    energy: float,
    electron_number: float,
    fermi_level: float,
    source: Path,
    frame_index: int,
    energy_key: str,
    forces_key: str,
    head: str,
    config_type: str,
) -> Atoms:
    atoms = Atoms(symbols=header.symbols, positions=positions, cell=header.cell, pbc=True)
    atoms.arrays[forces_key] = forces
    atoms.info[energy_key] = float(energy)
    atoms.info["fermi_level"] = float(fermi_level)
    atoms.info["electron_number"] = float(electron_number)
    atoms.info["electron_delta"] = float(electron_number - header.neutral_nelect)
    atoms.info["target_mu"] = float(header.target_mu) if header.target_mu is not None else math.nan
    atoms.info["neutral_nelect"] = float(header.neutral_nelect)
    atoms.info["source"] = source.as_posix()
    atoms.info["frame_index"] = int(frame_index)
    atoms.info["head"] = head
    atoms.info["config_type"] = config_type
    return atoms


def parse_selected_frames(
    path: Path,
    header: OutcarHeader,
    selected: set[int],
    args: argparse.Namespace,
) -> Iterator[FrameRecord]:
    last_ne: float | None = None
    last_fermi: float | None = None
    frame_index = 0
    pending: dict | None = None

    def finalize() -> FrameRecord | None:
        nonlocal pending
        if pending is None:
            return None
        frame = pending
        pending = None
        if frame.get("energy") is None or frame.get("electron_number") is None or frame.get("fermi_level") is None:
            return None
        atoms = make_atoms(
            header=header,
            positions=frame["positions"],
            forces=frame["forces"],
            energy=frame["energy"],
            electron_number=frame["electron_number"],
            fermi_level=frame["fermi_level"],
            source=path,
            frame_index=frame["frame_index"],
            energy_key=args.energy_key,
            forces_key=args.forces_key,
            head=args.head,
            config_type=args.config_type,
        )
        return FrameRecord(atoms=atoms, frame_index=frame["frame_index"])

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        lines = iter(handle)
        for line in lines:
            match = NUMBER_ELECTRON_RE.search(line)
            if match:
                last_ne = float(match.group(1))
            match = FERMI_RE.search(line)
            if match:
                last_fermi = float(match.group(1))
            match = SIGMA0_RE.search(line)
            if match and pending is not None:
                pending["energy_without_entropy"] = float(match.group(1))
                pending["energy"] = float(match.group(2))
            match = TOTEN_RE.search(line)
            if match and pending is not None and pending.get("energy") is None:
                pending["energy"] = float(match.group(1))

            if not (line.startswith(" POSITION") and "TOTAL-FORCE" in line):
                continue

            record = finalize()
            if record is not None:
                yield record

            frame_index += 1
            try:
                next(lines)
            except StopIteration:
                break

            positions = []
            forces = []
            for _ in range(len(header.symbols)):
                try:
                    row = next(lines)
                except StopIteration:
                    break
                parts = row.split()
                if len(parts) < 6:
                    continue
                positions.append([float(parts[0]), float(parts[1]), float(parts[2])])
                forces.append([float(parts[3]), float(parts[4]), float(parts[5])])

            if frame_index in selected and len(positions) == len(header.symbols):
                pending = {
                    "frame_index": frame_index,
                    "positions": np.array(positions, dtype=float),
                    "forces": np.array(forces, dtype=float),
                    "electron_number": last_ne,
                    "fermi_level": last_fermi,
                    "energy": None,
                    "energy_without_entropy": None,
                }

        record = finalize()
        if record is not None:
            yield record


def split_indices(indices: list[int], train_fraction: float, valid_fraction: float) -> tuple[set[int], set[int], set[int]]:
    n_total = len(indices)
    if n_total == 0:
        return set(), set(), set()
    if n_total == 1:
        return set(indices), set(), set()
    if n_total == 2:
        return set(indices[:1]), set(), set(indices[1:])

    n_valid = max(1, int(round(n_total * valid_fraction)))
    n_test = max(1, int(round(n_total * (1.0 - train_fraction - valid_fraction))))
    n_train = n_total - n_valid - n_test
    if n_train < 1:
        n_train = 1
        overflow = n_train + n_valid + n_test - n_total
        while overflow > 0 and n_valid > 1:
            n_valid -= 1
            overflow -= 1
        while overflow > 0 and n_test > 1:
            n_test -= 1
            overflow -= 1
    return (
        set(indices[:n_train]),
        set(indices[n_train : n_train + n_valid]),
        set(indices[n_train + n_valid :]),
    )


def flush_frames(path: Path, frames: list[Atoms]) -> None:
    if frames:
        write(path, frames, format="extxyz", append=path.exists())
        frames.clear()


def main() -> None:
    args = parse_args()
    frac_sum = args.train_fraction + args.valid_fraction + args.test_fraction
    if not np.isclose(frac_sum, 1.0):
        raise ValueError(f"Split fractions must sum to 1.0, got {frac_sum}")

    datasource = Path(args.datasource).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    outcars = find_outcars(read_datasource(datasource), args.outcar_name)
    if not outcars:
        raise FileNotFoundError(f"No {args.outcar_name} files found from {datasource}")

    output_paths = {
        "train": output_dir / "train.xyz",
        "valid": output_dir / "valid.xyz",
        "test": output_dir / "test.xyz",
    }
    for path in output_paths.values():
        if path.exists():
            path.unlink()
    buffers = {"train": [], "valid": [], "test": []}
    frame_counts = {"train": 0, "valid": 0, "test": 0}
    summary = {
        "datasource": str(datasource),
        "output_dir": str(output_dir),
        "max_frames_per_outcar": args.max_frames_per_outcar,
        "mode": "full" if args.max_frames_per_outcar <= 0 else "sampled",
        "sources": [],
        "skipped_sources": [],
    }

    for outcar in outcars:
        try:
            header = parse_header(outcar)
        except ValueError as exc:
            summary["skipped_sources"].append({"outcar": str(outcar), "error": str(exc)})
            continue
        frame_count = count_frames(outcar)
        selected = selected_indices(frame_count, args.max_frames_per_outcar, args.sampling)
        selected_list = sorted(selected)
        train_indices, valid_indices, test_indices = split_indices(
            selected_list, args.train_fraction, args.valid_fraction
        )
        source_counts = {"train": 0, "valid": 0, "test": 0}
        fermi_values: list[float] = []
        electron_values: list[float] = []
        for record in parse_selected_frames(outcar, header, selected, args):
            if record.frame_index in train_indices:
                split = "train"
            elif record.frame_index in valid_indices:
                split = "valid"
            elif record.frame_index in test_indices:
                split = "test"
            else:
                continue
            buffers[split].append(record.atoms)
            frame_counts[split] += 1
            source_counts[split] += 1
            fermi_values.append(record.atoms.info["fermi_level"])
            electron_values.append(record.atoms.info["electron_number"])
            if len(buffers[split]) >= args.write_batch_size:
                flush_frames(output_paths[split], buffers[split])

        summary["sources"].append(
            {
                "outcar": str(outcar),
                "total_frames": frame_count,
                "selected_frames": len(selected),
                "selected_frame_indices": selected_list if args.max_frames_per_outcar > 0 else "all",
                "written_frames": sum(source_counts.values()),
                "train_frames": source_counts["train"],
                "valid_frames": source_counts["valid"],
                "test_frames": source_counts["test"],
                "natoms": len(header.symbols),
                "symbols": sorted(set(header.symbols)),
                "neutral_nelect": header.neutral_nelect,
                "target_mu": header.target_mu,
                "fermi_level_min": min(fermi_values) if fermi_values else None,
                "fermi_level_max": max(fermi_values) if fermi_values else None,
                "electron_number_min": min(electron_values) if electron_values else None,
                "electron_number_max": max(electron_values) if electron_values else None,
            }
        )

    for split, buffer in buffers.items():
        flush_frames(output_paths[split], buffer)

    summary["num_frames"] = {
        "total": sum(frame_counts.values()),
        "train": frame_counts["train"],
        "valid": frame_counts["valid"],
        "test": frame_counts["test"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary["num_frames"], ensure_ascii=False))


if __name__ == "__main__":
    main()
