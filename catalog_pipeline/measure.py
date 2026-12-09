"""Measure a command's process tree RSS and per-process GPU memory (sampled)."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter


def measure(command, path):
    import psutil

    smi = shutil.which('nvidia-smi') or '/run/host/usr/bin/nvidia-smi'
    gpu_query = [smi, '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits']
    started = perf_counter()
    process = subprocess.Popen(command)
    parent = psutil.Process(process.pid)
    rss = peak_gpu = samples = 0
    gpu_error = None
    try:
        while process.poll() is None:
            try:
                tree = [parent, *parent.children(recursive=True)]
                mem, pids = 0, set()
                for p in tree:
                    try:
                        mem += p.memory_info().rss
                        pids.add(p.pid)
                    except psutil.NoSuchProcess:
                        continue
                rss = max(rss, mem)
                samples += 1
                if gpu_error is None:
                    try:
                        text = subprocess.check_output(gpu_query, text=True, stderr=subprocess.STDOUT, timeout=3)
                        total = 0
                        for row in text.splitlines():
                            if ',' in row:
                                pid, mib = map(str.strip, row.split(',', 1))
                                if pid.isdecimal() and int(pid) in pids:
                                    if not mib.isdecimal():
                                        raise ValueError(f'No process GPU memory counter for PID {pid}: {mib}')
                                    total += int(mib)
                        peak_gpu = max(peak_gpu, total)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        gpu_error = f'{exc}: {getattr(exc, "output", "")}'
            except psutil.NoSuchProcess:
                pass
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
        result = dict(exit=process.returncode, wall_seconds=perf_counter()-started, samples=samples,
                      peak_tree_rss_mib=rss/2**20, peak_process_vram_mib=peak_gpu if gpu_error is None else None,
                      gpu_counter_error=gpu_error)
        path.write_text(json.dumps(result, indent=2) + '\n')
    return process.returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('a command to measure is required')
    raise SystemExit(measure(command, args.metrics))
