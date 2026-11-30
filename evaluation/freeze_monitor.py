"""Writes RAM, swap and GPU state to a file every few seconds, synced to disk, so the last lines
survive a hard freeze (2026-11-24: the PC froze during a qwen3.8:27b eval with no log line).

    uv run python -m evaluation.freeze_monitor output/freeze-monitor.log [seconds] [stop-below-MiB]

With stop-below-MiB, when available RAM falls below it the monitor stops any running eval
(python -m evaluation.ragas_eval) and unloads the Ollama models, before the PC can freeze.
Cause found 2026-11-24: Ollama's llama-server keeps an 8 GB prompt cache in RAM by default;
the Ollama service now sets LLAMA_ARG_CACHE_RAM=0 (/etc/systemd/system/ollama.service.d/override.conf).
"""
import os
import subprocess
import sys
import time


def meminfo():
    values = {}
    with open('/proc/meminfo') as f:
        for line in f:
            key, rest = line.split(':', 1)
            values[key] = int(rest.split()[0]) // 1024  # MiB
    return values


def gpu():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,temperature.gpu,power.draw,utilization.gpu,'
                          'clocks.sm,clocks_throttle_reasons.active', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=10).stdout.strip()
    return out or 'nvidia-smi failed'


def main():
    path, interval = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5
    stop_below = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with open(path, 'a', buffering=1) as f:
        f.write('time | RAM available MiB | swap free MiB | GPU MiB, temp C, power W, util %, SM MHz, throttle\n')
        while True:
            m = meminfo()
            f.write(f"{time.strftime('%H:%M:%S')} | {m['MemAvailable']} | {m['SwapFree']} | {gpu()}\n")
            if stop_below and m['MemAvailable'] < stop_below:
                subprocess.run(['pkill', '-f', r'python.* -m evaluation\.ragas_eval'])
                for name in subprocess.run(['ollama', 'ps'], capture_output=True, text=True).stdout.split('\n')[1:]:
                    if name.split():
                        subprocess.run(['ollama', 'stop', name.split()[0]])
                f.write(f"{time.strftime('%H:%M:%S')} | SAFETY STOP: RAM below {stop_below} MiB, eval stopped, models unloaded\n")
            f.flush()
            os.fsync(f.fileno())
            time.sleep(interval)


if __name__ == '__main__':
    main()
