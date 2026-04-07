#!/usr/bin/env python3
"""kernel_db.py — SQLite training data pipeline for the self-improving compiler.

Every kernel compilation logs features + timing to a persistent database.
This feeds the learned cost model (Phase 1C), fusion GNN (Phase 1B),
and self-improving loop (Phase 3A).

The Bitter Lesson: every benchmark is training data. Don't waste it.

Schema:
  kernels:      one row per compiled kernel variant (features + timing)
  workloads:    one row per workload (model/op metadata)
  beam_runs:    one row per beam search run (search metadata)

Usage:
  # As library: auto-log during beam search
  from kernel_db import KernelDB
  db = KernelDB()
  db.log_kernel(features_dict, timing_us, workload_id, beam_run_id)

  # CLI: inspect the database
  python3 kernel_db.py stats
  python3 kernel_db.py export --format csv --output kernels.csv
  python3 kernel_db.py features --workload "gemm_*"
"""
import os, sys, json, time, sqlite3, hashlib
from pathlib import Path
from contextlib import contextmanager

DB_PATH = os.environ.get("KERNEL_DB_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_data.db"))


class KernelDB:
    """Persistent kernel compilation database."""

    def __init__(self, db_path=None):
        self.db_path = db_path or DB_PATH
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS workloads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            category TEXT,            -- gemm, conv2d, reduce, elementwise, attention, fused
            shape_key TEXT,           -- canonical shape string for grouping
            flops INTEGER,
            mem_bytes INTEGER,
            dtype TEXT DEFAULT 'float16',
            metadata TEXT,            -- JSON blob for extra info
            created_at REAL DEFAULT (unixepoch('now')),
            UNIQUE(name, shape_key)
        );

        CREATE TABLE IF NOT EXISTS beam_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            workload_id INTEGER REFERENCES workloads(id),
            beam_width INTEGER,
            n_candidates_total INTEGER,
            n_candidates_timed INTEGER,
            best_time_us REAL,
            search_time_s REAL,
            compile_time_s REAL,
            tinygrad_version TEXT,
            metadata TEXT,
            created_at REAL DEFAULT (unixepoch('now'))
        );

        CREATE TABLE IF NOT EXISTS kernels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            beam_run_id INTEGER REFERENCES beam_runs(id),
            workload_id INTEGER REFERENCES workloads(id),

            -- Identity
            ptx_hash TEXT,            -- SHA256 of PTX source (dedup)
            name TEXT,
            kernel_idx INTEGER,       -- index within a multi-kernel workload

            -- Launch geometry
            global_size TEXT,         -- JSON array
            local_size TEXT,
            threads_per_block INTEGER,
            grid_blocks INTEGER,

            -- Resource usage
            regs_per_thread INTEGER,
            smem_bytes INTEGER,
            occupancy REAL,

            -- Applied optimizations
            opts TEXT,                -- JSON array of applied Opt strings
            n_opts INTEGER,
            uses_tc INTEGER DEFAULT 0,

            -- Estimates from tinygrad
            est_flops INTEGER,
            est_mem_bytes INTEGER,
            est_lds_bytes INTEGER,
            n_uops INTEGER,

            -- PTX instruction mix
            ptx_lines INTEGER,
            ptx_ld_global INTEGER,
            ptx_st_global INTEGER,
            ptx_ld_shared INTEGER,
            ptx_st_shared INTEGER,
            ptx_mma_sync INTEGER DEFAULT 0,
            ptx_cp_async INTEGER DEFAULT 0,
            ptx_bar_sync INTEGER,
            ptx_fma INTEGER,

            -- Measured timing (ground truth)
            time_us REAL,             -- median
            time_min_us REAL,
            time_p99_us REAL,
            time_std_us REAL,

            -- Derived metrics
            arithmetic_intensity REAL,
            achieved_bw_gbs REAL,
            achieved_tflops REAL,
            bw_efficiency REAL,
            compute_efficiency REAL,
            gap_to_theory REAL,

            -- Roofline
            roofline_bound TEXT,      -- 'compute' or 'memory'
            theory_min_us REAL,

            created_at REAL DEFAULT (unixepoch('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_kernels_workload ON kernels(workload_id);
        CREATE INDEX IF NOT EXISTS idx_kernels_ptx_hash ON kernels(ptx_hash);
        CREATE INDEX IF NOT EXISTS idx_kernels_time ON kernels(time_us);
        CREATE INDEX IF NOT EXISTS idx_kernels_uses_tc ON kernels(uses_tc);
        CREATE INDEX IF NOT EXISTS idx_workloads_category ON workloads(category);
        """)
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # ── Workload registration ─────────────────────────────────────────

    def get_or_create_workload(self, name, category, shape_key, flops=0,
                                mem_bytes=0, dtype="float16", metadata=None):
        """Get existing workload ID or create new one."""
        row = self.conn.execute(
            "SELECT id FROM workloads WHERE name=? AND shape_key=?",
            (name, shape_key)
        ).fetchone()
        if row:
            return row[0]
        cur = self.conn.execute(
            """INSERT INTO workloads (name, category, shape_key, flops, mem_bytes, dtype, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (name, category, shape_key, flops, mem_bytes, dtype,
             json.dumps(metadata) if metadata else None)
        )
        self.conn.commit()
        return cur.lastrowid

    # ── Beam run logging ──────────────────────────────────────────────

    def log_beam_run(self, workload_id, beam_width, n_total, n_timed,
                     best_time_us, search_time_s, compile_time_s, metadata=None):
        cur = self.conn.execute(
            """INSERT INTO beam_runs
               (workload_id, beam_width, n_candidates_total, n_candidates_timed,
                best_time_us, search_time_s, compile_time_s, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (workload_id, beam_width, n_total, n_timed,
             best_time_us, search_time_s, compile_time_s,
             json.dumps(metadata) if metadata else None)
        )
        self.conn.commit()
        return cur.lastrowid

    # ── Kernel logging ────────────────────────────────────────────────

    def log_kernel(self, beam_run_id=None, workload_id=None, **kw):
        """Log one compiled kernel with features and timing.

        Pass any subset of the schema columns as keyword arguments.
        JSON-serializable values for list/dict columns (global_size, opts, etc.)
        are auto-serialized.
        """
        # Auto-serialize list/dict columns
        for col in ("global_size", "local_size", "opts"):
            if col in kw and not isinstance(kw[col], str):
                kw[col] = json.dumps(kw[col])

        kw["beam_run_id"] = beam_run_id
        kw["workload_id"] = workload_id

        cols = [k for k in kw if kw[k] is not None]
        vals = [kw[k] for k in cols]
        placeholders = ",".join(["?"] * len(cols))
        col_names = ",".join(cols)

        cur = self.conn.execute(
            f"INSERT INTO kernels ({col_names}) VALUES ({placeholders})", vals
        )
        self.conn.commit()
        return cur.lastrowid

    def log_kernel_from_ptx_analysis(self, ptx_info, timing, workload_id=None,
                                      beam_run_id=None, theory_us=None,
                                      flops=0, mem_bytes=0):
        """Log kernel from bench_kernels.py-style ptx_info + timing dicts."""
        ptx_hash = None
        if "src" in ptx_info:
            ptx_hash = hashlib.sha256(ptx_info["src"].encode()).hexdigest()[:16]

        # Derived metrics
        time_us = timing.get("median_us", 0)
        ai = flops / mem_bytes if mem_bytes > 0 else 0
        bw = mem_bytes / (time_us * 1e-6) / 1e9 if time_us > 0 else 0
        tflops = flops / (time_us * 1e-6) / 1e12 if time_us > 0 else 0
        gap = time_us / theory_us if theory_us and theory_us > 0 else None

        return self.log_kernel(
            beam_run_id=beam_run_id,
            workload_id=workload_id,
            ptx_hash=ptx_hash,
            name=ptx_info.get("name"),
            global_size=ptx_info.get("global_size"),
            local_size=ptx_info.get("local_size"),
            threads_per_block=ptx_info.get("threads_per_block"),
            regs_per_thread=ptx_info.get("regs"),
            smem_bytes=ptx_info.get("smem"),
            opts=ptx_info.get("opts"),
            n_opts=len(ptx_info.get("opts", [])),
            uses_tc=1 if ptx_info.get("uses_tc") else 0,
            ptx_lines=ptx_info.get("lines"),
            ptx_ld_global=ptx_info.get("ld_global"),
            ptx_st_global=ptx_info.get("st_global"),
            ptx_ld_shared=ptx_info.get("ld_shared"),
            ptx_st_shared=ptx_info.get("st_shared"),
            ptx_mma_sync=1 if ptx_info.get("mma_sync") else 0,
            ptx_cp_async=1 if ptx_info.get("cp_async") else 0,
            ptx_bar_sync=ptx_info.get("bar_sync"),
            ptx_fma=ptx_info.get("fma"),
            time_us=time_us,
            time_min_us=timing.get("min_us"),
            time_p99_us=timing.get("p99_us"),
            time_std_us=timing.get("std_us"),
            arithmetic_intensity=ai,
            achieved_bw_gbs=bw,
            achieved_tflops=tflops,
            bw_efficiency=bw / (ORIN_DRAM_BW_GBS) if bw > 0 else None,
            compute_efficiency=tflops / ORIN_TC_TFLOPS if tflops > 0 else None,
            gap_to_theory=gap,
            theory_min_us=theory_us,
            est_flops=flops,
            est_mem_bytes=mem_bytes,
        )

    # ── Queries ───────────────────────────────────────────────────────

    def stats(self):
        """Return summary statistics."""
        n_workloads = self.conn.execute("SELECT COUNT(*) FROM workloads").fetchone()[0]
        n_runs = self.conn.execute("SELECT COUNT(*) FROM beam_runs").fetchone()[0]
        n_kernels = self.conn.execute("SELECT COUNT(*) FROM kernels").fetchone()[0]
        n_timed = self.conn.execute("SELECT COUNT(*) FROM kernels WHERE time_us IS NOT NULL").fetchone()[0]
        n_tc = self.conn.execute("SELECT COUNT(*) FROM kernels WHERE uses_tc=1").fetchone()[0]

        categories = self.conn.execute(
            "SELECT category, COUNT(*) FROM workloads GROUP BY category"
        ).fetchall()

        return {
            "n_workloads": n_workloads,
            "n_beam_runs": n_runs,
            "n_kernels": n_kernels,
            "n_timed": n_timed,
            "n_tc": n_tc,
            "categories": dict(categories),
            "db_size_mb": round(os.path.getsize(self.db_path) / 1024 / 1024, 2),
        }

    def get_training_data(self, category=None, min_time_us=None):
        """Export (features, timing) pairs for cost model training.

        Returns list of dicts with numeric features and time_us target.
        """
        query = """
            SELECT k.threads_per_block, k.grid_blocks, k.regs_per_thread,
                   k.smem_bytes, k.occupancy, k.n_opts, k.uses_tc,
                   k.est_flops, k.est_mem_bytes, k.n_uops,
                   k.ptx_lines, k.ptx_ld_global, k.ptx_st_global,
                   k.ptx_ld_shared, k.ptx_st_shared, k.ptx_mma_sync,
                   k.ptx_bar_sync, k.ptx_fma,
                   k.time_us, k.arithmetic_intensity,
                   w.flops, w.mem_bytes, w.category
            FROM kernels k
            LEFT JOIN workloads w ON k.workload_id = w.id
            WHERE k.time_us IS NOT NULL
        """
        params = []
        if category:
            query += " AND w.category = ?"
            params.append(category)
        if min_time_us:
            query += " AND k.time_us >= ?"
            params.append(min_time_us)

        rows = self.conn.execute(query, params).fetchall()
        cols = ["threads_per_block", "grid_blocks", "regs_per_thread",
                "smem_bytes", "occupancy", "n_opts", "uses_tc",
                "est_flops", "est_mem_bytes", "n_uops",
                "ptx_lines", "ptx_ld_global", "ptx_st_global",
                "ptx_ld_shared", "ptx_st_shared", "ptx_mma_sync",
                "ptx_bar_sync", "ptx_fma",
                "time_us", "arithmetic_intensity",
                "workload_flops", "workload_mem_bytes", "category"]
        return [dict(zip(cols, row)) for row in rows]


# Constants for derived metrics
ORIN_DRAM_BW_GBS = 163.82
ORIN_TC_TFLOPS = 26.0


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Kernel training data pipeline")
    parser.add_argument("command", choices=["stats", "export", "features", "ingest"],
                        help="Command to run")
    parser.add_argument("--format", default="json", choices=["json", "csv"])
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--workload", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--json-file", default=None,
                        help="For 'ingest': import results from bench_kernels.py JSON")
    args = parser.parse_args()

    db = KernelDB()

    if args.command == "stats":
        s = db.stats()
        print(json.dumps(s, indent=2))

    elif args.command == "export":
        data = db.get_training_data(category=args.category)
        if args.format == "json":
            out = json.dumps(data, indent=2)
        else:
            import csv, io
            buf = io.StringIO()
            if data:
                writer = csv.DictWriter(buf, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)
            out = buf.getvalue()
        if args.output:
            with open(args.output, "w") as f:
                f.write(out)
            print(f"Exported {len(data)} records to {args.output}")
        else:
            print(out)

    elif args.command == "ingest":
        if not args.json_file:
            print("Usage: kernel_db.py ingest --json-file results.json")
            return
        with open(args.json_file) as f:
            results = json.load(f)
        n = 0
        for r in results:
            if "error" in r:
                continue
            wid = db.get_or_create_workload(
                name=r["name"], category=r.get("category", "unknown"),
                shape_key=r["name"],  # use name as shape key for now
                flops=r.get("flops", 0), mem_bytes=r.get("mem_bytes", 0),
            )
            for ki, ptx in enumerate(r.get("ptx", [])):
                timing = {
                    "median_us": r.get("median_us"),
                    "min_us": r.get("min_us"),
                    "p99_us": r.get("p99_us"),
                    "std_us": r.get("std_us"),
                }
                db.log_kernel_from_ptx_analysis(
                    ptx, timing, workload_id=wid,
                    theory_us=r.get("theory_us"),
                    flops=r.get("flops", 0), mem_bytes=r.get("mem_bytes", 0),
                )
                n += 1
        print(f"Ingested {n} kernels from {args.json_file}")

    elif args.command == "features":
        data = db.get_training_data(category=args.category)
        if not data:
            print("No training data yet. Run bench_kernels.py and ingest results.")
            return
        # Print feature summary
        import numpy as np_
        times = [d["time_us"] for d in data if d["time_us"]]
        print(f"Records: {len(data)}")
        print(f"Time range: {min(times):.1f} - {max(times):.1f} µs")
        print(f"Median time: {np_.median(times):.1f} µs")
        tc_pct = sum(1 for d in data if d["uses_tc"]) / len(data)
        print(f"TC usage: {tc_pct:.1%}")
        cats = {}
        for d in data:
            c = d.get("category", "?")
            cats[c] = cats.get(c, 0) + 1
        print(f"Categories: {cats}")

    db.close()


if __name__ == "__main__":
    main()
