"""Extract counts from published task-level means. Verify against known item-level runs."""

import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fetch import R, sources, PIN


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(name, d):
    f = R / name
    b = json.dumps(
        d, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if f.exists():
        need(f.read_bytes() == b, "Changed fixture " + name)
    else:
        with f.open("xb") as h:
            h.write(b)


def prepare(base):
    lookup = {
        tag: json.loads((R.parent / path / "panels.json").read_bytes())
        for tag, path in [("14", ""), ("2", "replication"), ("15", "suite")]
    }
    tasks = sorted(lookup["14"])
    sizes = {t: lookup["14"][t]["1250"]["n"] for t in tasks}
    selected = pa.array(tasks)
    stats = Counter()
    tracks = defaultdict(lambda: defaultdict(dict))
    metrics = re.compile(r"'acc_per_char': ([0-9.eE+-]+)(?:,|})")
    for p in sources(base):
        for table in pq.ParquetFile(p).iter_batches(
            batch_size=8192,
            columns=["data", "params", "seed", "step", "task", "metrics"],
            use_threads=False,
        ):
            stats["rows"] += len(table)
            table = table.filter(pc.is_in(table.column("task"), value_set=selected))
            for key, size, seed, step, task, fields in zip(
                *(c.to_pylist() for c in table.columns), strict=True
            ):
                old = tracks[key, size, seed][step]
                hits = metrics.findall(fields)
                need(len(hits) == 1, "Metric unavailable")
                a = float(hits[0])
                n = sizes[task]
                h = round(a * n)
                need(
                    0 <= h <= n and abs(h / n - a) < 1e-12,
                    f"Cannot reconstruct count {(key,size,seed,step,task,a,n)}",
                )
                if task in old:
                    need(old[task] == h, "Conflicting rows")
                    stats["duplicates"] += 1
                old[task] = h
                stats["score_rows"] += 1
        print("Checked", p.name, stats, flush=True)
    need(stats["rows"] == 1410750, "Not the train split")
    # Match seed aliases by complete overlap. This cannot change the primary cohort.
    links = {}
    for (key, size, seed), runs in tracks.items():
        if key != "DCLM-Baseline" or size != "150M":
            continue
        distances = []
        for alias, panel in lookup.items():
            checked = different = 0
            for step, obs in runs.items():
                for task, score in obs.items():
                    if str(step) in panel[task]:
                        checked += 1
                        different += int(
                            score != panel[task][str(step)]["bits"].count("1")
                        )
            distances.append((different, -checked, alias))
        print("Cross-source distances", seed, sorted(distances), flush=True)
        diff, neg, tag = min(distances)
        need(
            diff == 0 and neg <= -100 and sorted(distances)[1][0] > 0,
            "Cannot match aliases to official archive",
        )
        links[seed] = dict(
            seed=tag,
            identical=-neg,
            matches={
                str(step): [obs[t] for t in tasks]
                for step, obs in runs.items()
                if str(step) in lookup[tag][tasks[0]]
            },
            steps_in_common=sorted(set(runs) & set(map(int, lookup[tag][tasks[0]]))),
            absent_from_train=sorted(set(map(int, lookup[tag][tasks[0]])) - set(runs)),
        )
    need({r["seed"] for r in links.values()} == set(lookup), "Missing source")
    cohort = []
    for (key, size, seed), steps in sorted(tracks.items()):
        positive = []
        hold = key == "DCLM-Baseline"
        stats["tracks"] += 1
        if hold:
            stats["baseline_tracks"] += 1
        for step, row in sorted(steps.items()):
            if step <= 0:
                stats["zero_steps"] += 1
                continue
            if set(row) != set(tasks):
                stats["incomplete_steps"] += 1
                continue
            stats["complete_steps"] += 1
            if not hold:
                positive.append([step] + [row[t] for t in tasks])
        if hold:
            continue
        if len(positive) < 2:
            stats["short_tracks"] += 1
            continue
        cohort.append([key, size, seed, positive])
    print("Population", stats, len(cohort), flush=True)
    table = dict(
        stats=stats,
        cohort=cohort,
        sizes=sizes,
        tasks=tasks,
        aliases=links,
        source=PIN["sha"],
    )
    write("counts.json", table)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
