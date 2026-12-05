import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 hash of any JSON-serializable candidate/state."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ProvenanceLogger:
    """
    Lightweight provenance & checkpoint tracker for OpenRSI Physics Commons solvers.
    Records CLI command, git state, seeds, warm-start origins, intermediate candidate
    hashes, and final artifact hashes into `generation.log` and `provenance.json`.
    """

    def __init__(
        self,
        problem_id: str,
        out_dir: str | Path = ".",
        seeds: Optional[List[int]] = None,
        warm_start_origin: str = "Purely synthetic/random initialization (no external tables or literature waveforms).",
        permitted_inputs: Optional[List[str]] = None,
    ):
        self.problem_id = problem_id
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "generation.log"
        self.manifest_path = self.out_dir / "provenance.json"
        self.t0 = time.monotonic()

        self.manifest: Dict[str, Any] = {
            "problem_id": problem_id,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "command": " ".join(sys.argv),
            "cwd": str(Path.cwd()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "git_commit": self._get_git_head(),
            "seeds": seeds if seeds is not None else [],
            "warm_start_origin": warm_start_origin,
            "permitted_inputs": permitted_inputs or [],
            "checkpoints": [],
            "final_artifacts": {},
        }

        self._write_header()
        self._flush_manifest()

    def _get_git_head(self) -> str:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except Exception:
            return "untracked"

    def _write_header(self) -> None:
        lines = [
            f"=== PROVENANCE LOG: {self.problem_id} ===",
            f"Started (UTC) : {self.manifest['started_utc']}",
            f"Command       : {self.manifest['command']}",
            f"Git HEAD      : {self.manifest['git_commit']}",
            f"Seeds         : {self.manifest['seeds']}",
            f"Warm-Start    : {self.manifest['warm_start_origin']}",
            f"Inputs        : {self.manifest['permitted_inputs']}",
            "-" * 72,
        ]
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _flush_manifest(self) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2)

    def log_step(
        self,
        stage: str,
        step: int | str,
        metrics: Dict[str, Any],
        candidate_state: Any = None,
        note: str = "",
    ) -> str:
        """
        Logs an optimization milestone or improvement along with the SHA-256
        hash of the intermediate candidate array/dictionary.
        """
        elapsed = round(time.monotonic() - self.t0, 3)
        state_hash = canonical_sha256(candidate_state) if candidate_state is not None else "none"
        metric_str = " | ".join(f"{k}={v}" for k, v in metrics.items())
        line = (
            f"[{elapsed:9.3f}s] stage={stage} step={step} | {metric_str} "
            f"| sha256={state_hash[:16]}..."
        )
        if note:
            line += f" | note={note}"

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        self.manifest["checkpoints"].append(
            {
                "elapsed_s": elapsed,
                "stage": stage,
                "step": step,
                "metrics": metrics,
                "sha256": state_hash,
                "note": note,
            }
        )
        self._flush_manifest()
        return state_hash

    def finalize(self, artifact_paths: List[str | Path], summary_note: str = "") -> None:
        """Records final submission file SHA-256 hashes and completion timestamp."""
        self.manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.manifest["total_elapsed_s"] = round(time.monotonic() - self.t0, 3)
        for p in artifact_paths:
            path = Path(p)
            if path.exists():
                self.manifest["final_artifacts"][str(path)] = file_sha256(path)

        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write("-" * 72 + "\n")
            f.write(f"Finished (UTC): {self.manifest['finished_utc']} ({self.manifest['total_elapsed_s']}s)\n")
            for k, v in self.manifest["final_artifacts"].items():
                f.write(f"Artifact      : {k} -> sha256={v}\n")
            if summary_note:
                f.write(f"Summary       : {summary_note}\n")

        self._flush_manifest()
