"""SO-101 夹爪实验一。probe 只读；record 使用人工主从遥操。"""
import argparse
import csv
import json
import math
import queue
import statistics
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from gripper_pilot_hw import DEFAULT_FOLLOWER, DEFAULT_LEADER, open_pilot
from gripper_pilot_report import write_report

PERIOD = 1 / 30
CONDITIONS = {"empty": "空夹", "block": "硬块", "body": "鸭子身体", "edge": "鸭子边缘"}
OUTCOMES = {"held": "抬起并保持", "empty": "未抬起", "slipped": "抬起后滑落", "unsure": "不确定 / 作废"}
SERIES = [("position_raw", "Position (ticks)"), ("velocity", "Velocity (sign to verify)"),
          ("load", "Load (register)"), ("current", "Current (register)")]
SAMPLE_FIELDS = ("t_s period_ms cycle_ms trial condition trial_s command_pct position_raw "
                 "velocity_raw load_raw current_raw velocity load current read_ms").split()
TRIAL_FIELDS = "trial condition start_s end_s outcome".split()


def wait_for_tick(previous_deadline, stop):
    deadline = previous_deadline + PERIOD
    now = time.perf_counter()
    if deadline < now:
        deadline += math.ceil((now - deadline) / PERIOD) * PERIOD
    stop.wait(max(0, deadline - time.perf_counter()))
    return deadline


def probe(port):
    stop = threading.Event()
    rows = []
    with open_pilot(port) as device:
        print(json.dumps(device.metadata, ensure_ascii=False, indent=2), flush=True)
        print("只读采样 3 秒。", flush=True)
        deadline = time.perf_counter()
        start = deadline
        while time.perf_counter() - start < 3:
            rows.append((time.perf_counter(), device.sample()))
            deadline = wait_for_tick(deadline, stop)
    hz = (len(rows) - 1) / (rows[-1][0] - rows[0][0]) if len(rows) > 1 else 0
    print(f"{len(rows)} 条有效反馈，实际 {hz:.1f} Hz。最后一条：")
    print(json.dumps(rows[-1][1], ensure_ascii=False, indent=2))
    reads = sorted(r["read_ms"] for _, r in rows)
    print(f"反馈读取 p50/p95：{statistics.median(reads):.2f} / "
          f"{reads[math.ceil(.95 * len(reads)) - 1]:.2f} ms。静止时只能确认能读到数据。")


def capture(follower, leader, folder, commands, updates, stop):
    """Only this thread owns the serial devices and CSV files."""
    try:
        with open_pilot(follower, leader) as device:
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "hardware.json").write_text(
                json.dumps(device.metadata, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            with (folder / "samples.csv").open("x", encoding="utf-8", newline="", buffering=1) as sf, \
                 (folder / "trials.csv").open("x", encoding="utf-8", newline="", buffering=1) as tf:
                samples = csv.DictWriter(sf, SAMPLE_FIELDS)
                trials = csv.DictWriter(tf, TRIAL_FIELDS)
                samples.writeheader()
                trials.writeheader()
                updates.put(("ready", str(folder)))
                number, condition, trial_start = 0, "", None
                origin = deadline = time.perf_counter()
                previous = None
                while True:
                    start = time.perf_counter()
                    t = start - origin
                    while not commands.empty():
                        action, name = commands.get()
                        if action == "start" and trial_start is None:
                            number += 1
                            condition, trial_start = name, t
                        elif action == "end" and trial_start is not None:
                            trials.writerow(dict(trial=number, condition=condition, start_s=trial_start,
                                                  end_s=t, outcome=name))
                            condition, trial_start = "", None
                    if stop.is_set():
                        break  # an unfinished trial keeps its samples, without an outcome
                    values = device.sample()
                    row = dict(t_s=round(t, 6), period_ms="" if previous is None else (start-previous)*1000,
                               trial=number if condition else "", condition=condition,
                               trial_s=round(t-trial_start, 6) if condition else "",
                               cycle_ms=(time.perf_counter()-start)*1000, **values)
                    samples.writerow(row)
                    updates.put(("sample", row))
                    previous = start
                    deadline = wait_for_tick(deadline, stop)
    except Exception as error:
        updates.put(("error", f"{type(error).__name__}: {error}"))
    finally:
        if (folder / "samples.csv").is_file():
            try:
                write_report(folder)
            except Exception as error:
                updates.put(("error", f"CSV 已保存，生成报告时出错：{error}"))
        updates.put(("done", None))


def record(args):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("SO-101 夹爪实验一 · 人工遥操")
    folder = Path(args.output).expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    commands, updates = queue.SimpleQueue(), queue.SimpleQueue()
    stop = threading.Event()
    history = deque(maxlen=180)
    active, finished, ready, error_seen = False, False, False, False
    counts = dict.fromkeys(CONDITIONS, 0)
    state = tk.StringVar(value="正在连接主臂和从臂……")
    timing = tk.StringVar()
    ttl = ttk.Label(root, textvariable=state, wraplength=800)
    ttl.pack(anchor="w", padx=10, pady=(8, 2))
    ttk.Label(root, text="张开夹爪并准备就绪后点条件 → 操作主臂闭合、短暂停留、试抬 → 点实际结果。").pack(anchor="w", padx=10)
    starts = ttk.Frame(root)
    ends = ttk.Frame(root)
    starts.pack(anchor="w", padx=10, pady=3)
    ends.pack(anchor="w", padx=10, pady=3)
    start_buttons, end_buttons = {}, {}
    current = ""

    def refresh():
        for key, button in start_buttons.items():
            button.configure(state="normal" if ready and not active and not stop.is_set() else "disabled",
                             text=f"{CONDITIONS[key]} ({counts[key]})")
        for button in end_buttons.values():
            button.configure(state="normal" if active and not stop.is_set() else "disabled")

    def begin(key):
        nonlocal active, current
        current, active = key, True
        commands.put(("start", key))
        state.set(f"记录中：{CONDITIONS[key]}。用主臂闭合并试抬，然后标实际结果。")
        refresh()

    def end(key):
        nonlocal active
        commands.put(("end", key))
        counts[current] += 1
        active = False
        state.set("已标记。重新张开、放好下一个物体，再选条件。")
        refresh()

    for key in CONDITIONS:
        button = ttk.Button(starts, command=lambda k=key: begin(k))
        button.pack(side="left", padx=3)
        start_buttons[key] = button
    for key, label in OUTCOMES.items():
        button = ttk.Button(ends, text=label, command=lambda k=key: end(k))
        button.pack(side="left", padx=3)
        end_buttons[key] = button
    refresh()
    ttk.Label(root, textvariable=timing).pack(anchor="w", padx=10)
    plot = tk.Canvas(root, width=760, height=350, bg="white", highlightthickness=0)
    plot.pack(fill="both", expand=True, padx=10, pady=4)

    def draw():
        plot.delete("all")
        w, h = plot.winfo_width(), plot.winfo_height()
        span = 6.0
        last = history[-1]["t_s"]
        for i, (key, label) in enumerate(SERIES):
            top, bottom = i*h/4+8, (i+1)*h/4-7
            data = [(r["t_s"], r[key]) for r in history if last-r["t_s"] <= span]
            lo = min(v for _, v in data)
            hi = max(v for _, v in data)
            plot.create_text(3, top, anchor="nw", text=f"{label}   {data[-1][1]:g}", fill="#143844")
            plot.create_text(3, top+18, anchor="nw", text=f"range {lo:g} .. {hi:g}", fill="#536968")
            plot.create_line(202, bottom, w-5, bottom, fill="#bccac9")
            if len(data) >= 2:
                coords = []
                for t, val in data:
                    x = w-5 - (last-t)/span*(w-208)
                    y = (top+bottom)/2 if hi == lo else bottom - (val-lo)/(hi-lo)*(bottom-top)
                    coords.extend((x,y))
                plot.create_line(*coords, fill="#177e77", width=2)
        last_row = history[-1]
        timing.set(f'反馈读取 {last_row["read_ms"]:.1f} ms   本轮遥操及反馈 {last_row["cycle_ms"]:.1f} ms'
                   + (f'   相邻轮间隔 {last_row["period_ms"]:.1f} ms' if last_row["period_ms"] != "" else ""))

    def close():
        if finished:
            root.destroy()
            return
        stop.set()
        refresh()
        state.set("正在停止遥操并保存数据……")

    ttk.Button(root, text="结束并保存", command=close).pack(anchor="e", padx=10, pady=6)
    root.protocol("WM_DELETE_WINDOW", close)
    worker = threading.Thread(target=capture, args=(args.follower, args.leader, folder, commands, updates, stop))
    worker.start()

    def poll():
        nonlocal ready, finished, error_seen
        changed = False
        while not updates.empty():
            event, value = updates.get()
            if event == "ready":
                ready = True
                state.set("人工遥操已连接。选一个条件开始。")
                print(f"保存到 {value}", flush=True)
                refresh()
            elif event == "sample":
                history.append(value)
                changed = True
            elif event == "error":
                error_seen = True
                print(value, file=sys.stderr, flush=True)
                state.set(value)
            elif event == "done":
                ready, finished = False, True
                stop.set()
                refresh()
                if not error_seen:
                    print(f"已保存：{folder}", flush=True)
                    root.destroy()
                    return
        if changed:
            draw()
        if not finished:
            root.after(100, poll)

    root.after(100, poll)
    try:
        root.mainloop()
    finally:
        stop.set()
        worker.join()
    return int(error_seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "record"))
    parser.add_argument("--follower", default=DEFAULT_FOLLOWER)
    parser.add_argument("--leader", default=DEFAULT_LEADER)
    parser.add_argument("--output", default=Path(__file__).resolve().parent / "gripper_pilot_runs")
    args = parser.parse_args()
    needed = [args.follower] if args.mode == "probe" else [args.follower, args.leader]
    for port in needed:
        if not Path(port).exists():
            parser.exit(2, f"找不到串口 {port}。接上对应 USB 后用 ls -l /dev/serial/by-id/ 查询。\n")
    if args.mode == "probe":
        probe(args.follower)
        return 0
    return record(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        sys.exit(f"{type(exc).__name__}: {exc}")
