"""离线汇总夹爪台架采样。用法：python gripper_pilot_report.py RUN_DIR"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont


CONDITIONS = {"empty": "Empty", "block": "Block", "body": "Duck body", "edge": "Duck edge"}
CONDITION_ZH = {"empty": "空夹", "block": "硬块", "body": "鸭身", "edge": "鸭边"}
COLORS = {"empty": "#5e636e", "block": "#137088", "body": "#95620b", "edge": "#a54658"}
SIGNALS = {
    "position_raw": ("Position", "encoder ticks"),
    "velocity": ("Velocity", "bit-15 candidate"),
    "load": ("Load", "raw counts"),
    "current": ("Current", "raw counts"),
}
OUTCOMES = {"held": "抬起并保持", "empty": "未抬起", "slipped": "抬起后滑落", "unsure": "不确定 / 作废"}
NOMINAL_MS = 1000 / 30


def number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def read_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile95(values):
    ordered = sorted(values)
    at = 0.95 * (len(ordered) - 1)
    low, high = math.floor(at), math.ceil(at)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def metric_line(rows, key, label):
    values = [v for row in rows if (v := number(row.get(key))) is not None and v >= 0]
    if not values:
        return f"{label}：无有效值"
    return f"{label}：中位数 {median(values):.2f} ms，P95 {percentile95(values):.2f} ms（n={len(values)}）"


def timing_lines(samples):
    periods = [v for row in samples if (v := number(row.get("period_ms"))) is not None and v > 0]
    lines = [
        metric_line(samples, "read_ms", "传感器读取耗时"),
        metric_line(samples, "cycle_ms", "循环工作耗时"),
    ]
    if not periods:
        return lines + ["有效采样率及相邻周期统计：无有效间隔（至少需要两个采样点）"]
    slow = sum(p > 1.10 * NOMINAL_MS for p in periods)
    missed = sum(max(0, math.floor(p / NOMINAL_MS + 0.5) - 1) for p in periods)
    lines.extend([
        f"有效采样率：{1000 * len(periods) / sum(periods):.2f} Hz（覆盖 {sum(periods) / 1000:.2f} s 的 {len(periods)} 个有效间隔）",
        f"相邻采样周期：中位数 {median(periods):.2f} ms，P95 {percentile95(periods):.2f} ms，最大 {max(periods):.2f} ms",
        f"慢周期：{slow}/{len(periods)}（{100 * slow / len(periods):.1f}%），阈值为目标周期加 10%（> {1.10 * NOMINAL_MS:.2f} ms）",
        f"推算漏过的 30 Hz 时隙：约 {missed} 个。将每个间隔除以 {NOMINAL_MS:.3f} ms 后就近取整，再累计超过一个周期的部分。该数仅描述时间间隔，无法确认图像、总线或传感器丢帧。",
    ])
    return lines


def direction_lines(samples):
    same = Counter()
    total = Counter()
    for before, after in zip(samples, samples[1:]):
        a, b = number(before.get("position_raw")), number(after.get("position_raw"))
        v = number(after.get("velocity"))
        period = number(after.get("period_ms"))
        if None in (a, b, v, period) or not 0 < period < 2 * NOMINAL_MS:
            continue
        delta = b - a
        if not 2 <= abs(delta) < 2048 or v == 0:
            continue
        sign = "增" if delta > 0 else "减"
        total[sign] += 1
        same[sign] += (v * delta > 0)
    return ["速度符号自检：按本机驱动的 BIT15 符号幅值候选解码，与相邻位置变化方向核对。",
            "  " + "，".join(f"位置{k}时同向 {same[k]}/{total[k]} 帧" for k in ("增", "减")) +
            "。两个方向都要有平顺运动的样本。若明显不符，请核对固件，不用此速度列作结论。"]


def condition_lines(traces, trials, complete, cond):
    ids = [i for i in complete if trials[i]["condition"] == cond]
    outcomes = Counter(trials[i]["outcome"] for i in ids)
    lines = [f"{CONDITION_ZH[cond]}：已结束 {len(ids)} 次（" +
             "，".join(f"{label} {outcomes[k]}" for k, label in OUTCOMES.items()) + "）"]
    for index, key in enumerate(SIGNALS):
        summaries = []
        high_effort = []
        for trial_id in ids:
            values = [point[index + 1] for point in traces[cond].get(trial_id, [])
                      if point[index + 1] is not None]
            if values:
                summaries.append(median(values))
                if key in ("load", "current"):
                    high_effort.append(percentile95([abs(value) for value in values]))
        if summaries:
            lines.append(f"  {key}：{median(summaries):.2f}，范围 [{min(summaries):.2f}, {max(summaries):.2f}]，n={len(summaries)} 抓")
        if high_effort:
            lines.append(f"    单抓 |{key}| 的 P95：中位数 {median(high_effort):.2f}，范围 [{min(high_effort):.2f}, {max(high_effort):.2f}]")
    return lines


def plot_traces(path, traces, complete):
    width, height = 1680, 1070
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    fonts = {}
    for size in (13, 16, 18, 22, 30):
        try:
            fonts[size] = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            fonts[size] = ImageFont.load_default()

    def label(x, y, value, size=16, color="#273746", anchor="la"):
        draw.text((x, y), value, font=fonts[size], fill=color, anchor=anchor)

    label(32, 20, "Gripper pilot  /  Signal traces", 30)
    label(33, 67, "One line per trial. Time zero = manual start marker. Pale traces = no matching end record. Each row shares one vertical scale.", 18)
    valid_times = [p[0] for groups in traces.values() for points in groups.values() for p in points]
    t_max = max(0.1, max(valid_times, default=1))
    x_origin, col_width, row_height = 208, 362, 211
    for col, (cond, name) in enumerate(CONDITIONS.items()):
        label(x_origin + col * col_width + 140, 110, name, 22, COLORS[cond], "ma")

    for index, (key, (title, unit)) in enumerate(SIGNALS.items()):
        values = [p[index + 1] for groups in traces.values() for points in groups.values()
                  for p in points if p[index + 1] is not None]
        low, high = (min(values), max(values)) if values else (0, 1)
        margin = max((high - low) * 0.06, 0.5)
        low, high = low - margin, high + margin
        y_top = 165 + index * row_height
        y_end = y_top + 155
        label(30, y_top + 45, title, 22)
        label(30, y_top + 80, unit, 16)
        for col, cond in enumerate(CONDITIONS):
            left = x_origin + col * col_width
            right = left + col_width - 38
            for fraction in (0, 0.5, 1):
                y = round(y_end - fraction * (y_end - y_top))
                draw.line((left, y, right, y), fill="#dce1e5")
                if col == 0:
                    label(left - 8, y, f"{low + fraction*(high-low):.3g}", 13, anchor="rm")
                x = round(left + fraction * (right - left))
                draw.line((x, y_top, x, y_end), fill="#e8ebee")
                if index == len(SIGNALS) - 1:
                    label(x, y_end + 7, f"{fraction*t_max:.2f}", 13, anchor="ma")
            seen = False
            for trial_id, points in traces[cond].items():
                color = COLORS[cond] if trial_id in complete else "#bbc4cc"
                previous = None
                for point in points:
                    t, value = point[0], point[index + 1]
                    if value is None:
                        previous = None
                        continue
                    seen = True
                    x = left + (right - left) * t / t_max
                    y = y_end - (y_end - y_top) * (value - low) / (high - low)
                    if previous and 0 <= t - previous[0] <= 0.25:
                        draw.line((previous[1], previous[2], x, y), fill=color, width=2)
                    else:
                        draw.ellipse((x-1, y-1, x+1, y+1), fill=color)
                    previous = (t, x, y)
            if not seen:
                label((left + right) / 2, (y_top + y_end) / 2, "No samples", 16, "#7c8790", "mm")
    label(width / 2, 1012, "Seconds after manual trial-start marker", 18, anchor="ma")
    image.save(path)


def write_report(folder: Path):
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    samples = read_rows(folder / "samples.csv")
    trial_rows = read_rows(folder / "trials.csv")
    trials = {r["trial"]: r for r in trial_rows if r.get("trial") and r.get("condition") in CONDITIONS}
    complete = {
        i for i, r in trials.items()
        if r.get("outcome") in OUTCOMES
        and (start := number(r.get("start_s"))) is not None
        and (end := number(r.get("end_s"))) is not None and end >= start
    }
    traces = {cond: defaultdict(list) for cond in CONDITIONS}
    observed = set(trials)
    skipped = 0
    missing_channels = 0
    for row in samples:
        cond, trial_id = row.get("condition"), row.get("trial")
        if cond not in CONDITIONS or not trial_id:
            continue
        observed.add(trial_id)
        if trial_id in trials and trials[trial_id]["condition"] != cond:
            skipped += 1
            continue
        t = number(row.get("trial_s"))
        if t is None and trial_id in trials:
            start = number(trials[trial_id].get("start_s"))
            stamp = number(row.get("t_s"))
            if start is not None and stamp is not None:
                t = stamp - start
        if t is None or t < 0:
            skipped += 1
            continue
        values = tuple(number(row.get(k)) for k in SIGNALS)
        missing_channels += any(v is None for v in values)
        if any(v is not None for v in values):
            traces[cond][trial_id].append((t, *values))

    unfinished = sorted(observed - complete)
    lines = ["夹爪台架预实验", "", f"采样记录 {len(samples)} 行，已结束 {len(complete)} 抓。",
             "未见完整结束标记（可能中断）：" + ("、".join(unfinished) if unfinished else "无"),
             f"已结束但没有可绘制采样：{sum(not traces[trials[i]['condition']].get(i) for i in complete)} 抓。"
             f"时间或条件不匹配而跳过 {skipped} 行，四通道中部分缺值 {missing_channels} 行。"]
    for name in ("samples.csv", "trials.csv"):
        if not (folder / name).is_file():
            lines.append(f"缺少输入文件 {name}。")
    lines.extend(["", "采样节奏（含抓次之外的采样）", *timing_lines(samples), *direction_lines(samples), "",
                  "按人工标记条件汇总；每次抓取先在整段内取中位数，再报告各抓中位数的中位数和范围。"
                  "部分缺测按通道剔除，未完成的抓次仅在图中标淡。"])
    for cond in CONDITIONS:
        lines.extend(condition_lines(traces, trials, complete, cond))
    lines.extend(["", "位置、负载、电流按小端无符号原始计数保存，速度按候选符号位解码。"
                  "固件与厂家表一致时负载单位为千分比、电流为 mA；单位需以实物核实。"
                  "人工起点与真实接触可能有偏移；整段中位数受闭爪和持物时长影响。报告未估计接触力或判定抓取成败。"])
    (folder / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_traces(folder / "traces.png", traces, complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    write_report(args.run_dir)
    print(args.run_dir / "summary.txt")
    print(args.run_dir / "traces.png")
