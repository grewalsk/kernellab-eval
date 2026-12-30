"""Bind the review service experiment to its two deployments and exact queue records."""

from pathlib import Path
from hashlib import sha256
from kernellab.spec import Plan, parse_json
from kernellab_traffic import _shortlist, _totals, policy
from scripts.client_results import check
from scripts.traffic_results import summarize


SELECTION = "473c7ddf28e50a1731a3def20f3b09c4f507d01bc1a9981a317f716de7a5f877"
EXTRA = "cb6e2925c595f504cb11c5c42491ba9833f5778d67efaf6db717de8cebc1b3d1"


def _record(path):
    return parse_json(Path(path).read_bytes())


def _verify_queue(row, summary, *, vocab):
    check(
        {k: v for k, v in row.items() if k not in ("passes", "reason")} == summary,
        "Different queue summaries",
    )
    if "passes" not in row:
        check(row.get("rejected") == ["queue_check"], "Missing queue measurements")
        return
    for role, trials in row["passes"].items():
        check(role in ("serial", "candidate") and len(trials) == 2, "Missing timed passes")
        for rows in trials:
            check(sorted(r["case"] for r in rows) == list(range(32)), "Incomplete client pass")
            check(
                min(r["start"] for r in rows) == 0
                and all(
                    r["ns"] > r["queued_ns"] >= 0
                    and 0 < r["peak_bytes"] <= 1024 * 2**20
                    and 1 <= r["width"] <= (1 if role == "serial" else 4)
                    for r in rows
                ),
                "Bad queue measurements",
            )
        check(_totals(trials) == row[role], "Incorrect speed or p95")
    a, b = row["candidate"], row["serial"]
    if row["name"] == Plan().name:
        check(a == b and set(row["passes"]) == {"serial"}, "Invalid fallback")
        return
    check(set(row["passes"]) == {"serial", "candidate"}, "Missing control")
    if not row["rejected"]:
        check(
            a["p95_ms"] <= b["p95_ms"] and a["total_ns"] <= 0.97 * b["total_ns"],
            "Timing gate missed",
        )
        scores = row["confirmation"]
        check(
            scores["values"] == scores["frames"] * vocab
            and scores["frames"] >= 32
            and scores["groups"] > 0,
            "Incomplete dispatch audit",
        )


def verify_choice(folder, selected):
    service = selected["service"]
    raw = _record(folder / "queue.json")
    check(service["policy"] == raw["policy"] == policy(8, 5), "Wrong tuning policy")
    check(service["selected"] == raw["selected"] == selected["name"], "Wrong client plan")
    check(service["release"] == selected["id"], "Invalid deployment")
    check(selected["identity"]["workload"] == SELECTION, "Wrong workload")
    conf = selected["policy"]
    check(
        conf["equivalence"] == "scores"
        and conf["min_quality"] == 0.75
        and conf["precision"] == "q4"
        and conf["max_batch"] == 4
        and conf["max_peak_mib"] == 1024
        and conf["rounds"] == 2
        and conf["max_p95_ratio"] == 1
        and conf["seed"] == 41
        and conf["min_gain"] == 0.03
        and conf["verify_all"],
        "Unexpected selection policy",
    )
    check(selected["profile"]["model"]["projections"]["head"][-1] == 151936, "Wrong vocabulary")
    for item in ("tune", "verify", "audit_control"):
        quality = selected[item] if item != "audit_control" else selected[item]["quality"]
        check(
            quality["accepted"]
            and quality["checked"] == 32
            and quality["score"] == quality["passed"] / 32 >= 0.75,
            "Check accuracy separately on each split",
        )
    before = [r["name"] for r in _shortlist(selected, 8)]
    after = [r["name"] for r in raw["verification"] if r["name"] != Plan().name]
    check(before == after and after, "Queue trial list changed")
    for single, compact in zip(raw["verification"], service["verification"], strict=True):
        _verify_queue(single, compact, vocab=151936)
    passing = [r for r in raw["verification"] if not r["rejected"]]
    winner = min(passing, key=lambda r: r["candidate"]["total_ns"])
    check(winner["name"] == raw["selected"], "Client selection failed")
    _verify_queue(raw["audit"], service["audit"], vocab=151936)
    check(
        raw["audit"]["name"] == winner["name"] and not raw["audit"]["rejected"],
        "Sealed queue audit failed",
    )
    for name in ("first", "reuse", "reopen"):
        launch = _record(folder / (name + ".json"))
        health = launch["health"]
        check(
            health["status"] == "ready"
            and health["plan"] == selected["name"]
            and health["release"] == selected["id"]
            and health["clients"] == 8
            and health["window_ms"] == 5
            and not health["quarantined"]
            and health["shadow"],
            "Invalid launch",
        )
        check(
            launch["ready_ns"] > 0
            and launch["tokens"] > 0
            and 0 < launch["peak"] <= 2400 * 2**20,
            "Startup measurements",
        )
        if selected["name"] != Plan().name:
            check(launch["matched"] is True, "Live answer failed shadow")


def client_study(folder, selected, prior):
    doc = _record(folder / "requests.json")
    fresh = _record(folder / "selected.json")
    initial = _record(folder / "prior.json")
    for key in ("device", "model", "runtime"):
        check(selected["identity"][key] == prior["identity"][key], "Incompatible deployments")
    check(
        doc["workload"] == fresh["workload"] == initial["workload"] == EXTRA,
        "Wrong additional trace",
    )
    check(
        doc["plan"] == selected["plan"] and doc["prior_plan"] == prior["plan"], "Different plan"
    )
    check(
        doc["release"] == selected["id"] and doc["fingerprint"] == selected["fingerprint"],
        "Different selected release",
    )
    check(
        doc["prior"] == prior["id"] and doc["prior_fingerprint"] == prior["fingerprint"],
        "Different prior release",
    )
    check(
        doc["deadline_ms"] == 500
        and doc["clients"] == [1, 8]
        and doc["seed"] == 443
        and doc["window_ms"] == 5,
        "Unexpected schedule",
    )
    check(doc["peak_limit"] == 1024 * 2**20 and doc["min_quality"] == 0.75, "Unexpected limits")
    check(
        doc["caps"] == [6] * 256 and doc["sizes"] == [1] * 256 and sum(doc["positive"]) == 128,
        "Incorrect labels or request shapes",
    )
    summary = summarize(doc, fresh, initial, vocab=151936)
    for count, rows in summary["results"].items():
        for role, arm in rows.items():
            arrived = [
                r["ns"]
                for t in doc["trials"]
                if t["clients"] == int(count) and t["role"] == role and t["pass"] >= 0
                for r in t["rows"]
                if doc["passed"][r["id"]]
            ]
            check(
                arm["requests"] == 768
                and len(arrived) == arm["correct"] == 3 * fresh["candidate_passed"],
                "Incomplete replies",
            )
            arm["correct_ns"] = sorted(arrived)
    summary.update(
        cache=selected["plan"]["cache"],
        window_ms=5,
        prompts=fresh["prompts"],
        passed=fresh["candidate_passed"],
        tokens=fresh["tokens"],
    )
    return summary


def verify_labels(folder):
    """Reconcile the external greedy pass with all three request ledgers."""
    proof = _record(folder / "label-check.json")
    external = Path(__file__).with_name("independent_reviews.py")
    check(sha256(external.read_bytes()).hexdigest() == proof["source"], "Greedy check changed")
    initial = folder.parent / "metal-reviews"
    previous = [
        _record(folder.parent / key / "clients/requests.json")
        for key in ("metal-reviews", "metal-cache")
    ]
    latest = _record(folder / "requests.json")
    labels = _record(initial / "labels/yelp.json")
    for result, records, truth, fingerprint in zip(
        proof["checks"],
        (previous, [latest]),
        (labels, latest["positive"]),
        (
            "42679d5f8929914a141ae3809974fc6960baa3233eaafe299ba211a61a5e8c71",
            "bb6f3e169f033f7dd4a89b5c8d6b1a1842e42d9aa4d53e298f919d664c8e3252",
        ),
        strict=True,
    ):
        check(
            sha256(bytes(truth)).hexdigest() == result["positive_sha256"] == fingerprint
            and len(truth) == result["prompts"],
            "Incorrect review labels",
        )
        for record in records:
            hits = record["passed"]
            check(
                result["workload"] == record["workload"]
                and result["correct_sha256"] == sha256(bytes(hits)).hexdigest()
                and all(type(x) is bool for x in hits)
                and len(hits) == len(truth)
                and sum(hits) == result["correct"]
                and sum(record["tokens"]) == result["tokens"]
                and record["tokens"] == [2] * len(hits),
                "The independent greedy reference disagrees",
            )
            for label, is_positive, other in (
                ("negative", False, "positive"),
                ("positive", True, "negative"),
            ):
                outcomes = [v for v, pos in zip(hits, truth, strict=True) if pos == is_positive]
                conf = result["confusion"][label]
                check(
                    all(type(v) is int and v >= 0 for v in conf.values())
                    and sum(conf.values()) == len(outcomes)
                    and conf[label] == sum(outcomes)
                    and conf[other] + conf["other"] == len(outcomes) - sum(outcomes),
                    "Incorrect confusion counts",
                )
