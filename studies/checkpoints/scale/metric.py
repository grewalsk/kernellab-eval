"""Optional source verification of alternate scoring. Requires pyarrow 24."""

import re
import sys
import json
from pathlib import Path
from collections import defaultdict, Counter
from prepare import need, write
from fetch import R, PIN, sources
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc


def collect(base):
    known = json.loads((R / "counts.json").read_bytes())
    sizes = known["sizes"]
    selected = pa.array(known["tasks"])
    totals = defaultdict(Counter)
    out = defaultdict(lambda: defaultdict(dict))
    fields = re.compile(r"'(acc_[a-z_]+|primary_metric)': ([0-9.eE+-]+)(?:,|})")
    for path in sources(base):
        for block in pq.ParquetFile(path).iter_batches(
            batch_size=8192,
            columns=["data", "params", "seed", "step", "task", "metrics"],
            use_threads=False,
        ):
            table = block.filter(pc.is_in(block.column("task"), value_set=selected))
            for data, size, seed, step, task, s in zip(
                *(c.to_pylist() for c in table.columns), strict=True
            ):
                obs = {k: float(v) for k, v in fields.findall(s)}
                n = sizes[task]
                target = obs.pop("primary_metric")
                hit = round(target * n)
                need(
                    0 <= hit <= n and abs(target - hit / n) < 1e-12,
                    "Noninteger metric for "
                    + str([data, size, seed, step, task, target]),
                )
                matches = [k for k, v in obs.items() if v == target]
                need(matches, "Non-accuracy metric")
                totals[task]["rows"] += 1
                totals[task].update(matches)
                key = (data, size, seed)
                need(task not in out[key][step], "Duplicate task")
                out[key][step][task] = hit
    mappings = {
        k: [
            field
            for field, v in counts.items()
            if v == counts["rows"] and field != "rows"
        ]
        for k, counts in totals.items()
    }
    need(all(mappings.values()), "No common accuracy field")

    def scores(key, step):
        return [step] + [out[key][step][t] for t in known["tasks"]]

    cohort = []
    for name, size, seed, rows in known["cohort"]:
        key = (name, size, seed)
        cohort.append([name, size, seed, [scores(key, r[0]) for r in rows]])
    alias = next(name for name, val in known["aliases"].items() if val["seed"] == "14")
    key = ("DCLM-Baseline", "150M", alias)
    guide = [scores(key, step) for step in sorted(out[key]) if step > 0]
    target = dict(
        totals=totals, mapping=mappings, cohort=cohort, source=PIN["sha"], guide=guide
    )
    write("alternate.json", target)
    print("Matched accuracy fields", mappings)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
