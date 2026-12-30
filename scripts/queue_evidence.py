"""Bind the review service experiment to its two deployments and exact queue records."""

from hashlib import sha256
from pathlib import Path
import random

from kernellab.spec import Plan, parse_json
from kernellab_traffic import _shortlist, _totals, policy
from scripts.client_results import check
from scripts.traffic_results import summarize


SELECTION = "473c7ddf28e50a1731a3def20f3b09c4f507d01bc1a9981a317f716de7a5f877"
EXTRA = "cb6e2925c595f504cb11c5c42491ba9833f5778d67efaf6db717de8cebc1b3d1"


def _record(path):
    return parse_json(Path(path).read_bytes())


def _verify_queue(row, summary, *, width, clients, vocab=151936):
    check(
        {k: v for k, v in row.items() if k not in ("passes", "reason")} == summary,
        "Different queue summaries",
    )
    if "passes" not in row:
        check(row.get("rejected") == ["queue_check"], "Missing queue measurements")
        return
    for role, trials in row["passes"].items():
        check(role in ("serial", "candidate") and len(trials) == 2, "Missing timed passes")
        order = list(range(32))
        rng = random.Random(41)
        for rows in trials:
            rng.shuffle(order)
            per_worker = [order[i::clients] for i in range(clients)]
            check(
                [r["case"] for r in rows] == [i for work in per_worker for i in work],
                "Incorrect client schedule",
            )
            for i in range(clients):
                block = rows[i * (32 // clients) : (i + 1) * (32 // clients)]
                check(
                    all(a["start"] + a["ns"] <= b["start"] for a, b in zip(block, block[1:])),
                    "Client issued another request before receiving a reply",
                )
            check(
                min(r["start"] for r in rows) == 0
                and all(
                    r["ns"] >= r["first_token_ns"] > r["queued_ns"] >= 0
                    and 0 < r["peak_bytes"] <= 1024 * 2**20
                    and 1 <= r["width"] <= (1 if role == "serial" else min(width, clients))
                    for r in rows
                ),
                "Bad queue measurements",
            )
        check(_totals(trials) == row[role], "Incorrect speed or p95")
    a, b = row["candidate"], row["serial"]
    if row["name"] == Plan().name:
        check(
            not row["rejected"] and a == b and set(row["passes"]) == {"serial"},
            "Invalid fallback",
        )
        return
    check(set(row["passes"]) == {"serial", "candidate"}, "Missing control")
    rejected = []
    if a["p95_ms"] > b["p95_ms"]:
        rejected.append("p95_regression")
    if a["total_ns"] > 0.97 * b["total_ns"]:
        rejected.append("gain_below_floor")
    if width > 1 and set(a["requests_by_width"]) == {"1"}:
        rejected.append("no_batch")
    check(row["rejected"] == rejected, "Queue decision disagrees with measured results")
    if not rejected:
        scores = row["confirmation"]
        check(
            scores["values"] == scores["frames"] * vocab
            and scores["frames"] >= 32
            and scores["groups"] > 0,
            "Incomplete dispatch audit",
        )


def verify_choice(folder, selected, *, clients=8):
    service = selected["service"]
    raw = _record(folder / "queue.json")
    check(service["policy"] == raw["policy"] == policy(clients, 5), "Wrong tuning policy")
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
        and conf["max_p95_ms"] is None
        and conf.get("max_first_token_ms") is None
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
    before = {r["name"]: Plan.read(r["plan"]).batch for r in _shortlist(selected, clients)}
    after = [r["name"] for r in raw["verification"] if r["name"] != Plan().name]
    check(list(before) == after, "Queue trial list changed")
    for single, compact in zip(raw["verification"], service["verification"], strict=True):
        _verify_queue(single, compact, width=before.get(single["name"], 1), clients=clients)
    passing = [r for r in raw["verification"] if not r["rejected"]]
    kept_stock = raw["selected"] == Plan().name
    check(
        passing
        and len(raw["verification"]) == len(before) + int(kept_stock)
        and (not kept_stock or len(passing) == 1),
        "Fallback must be the only option",
    )
    winner = min(passing, key=lambda r: r["candidate"]["total_ns"])
    check(winner["name"] == raw["selected"], "Client selection failed")
    _verify_queue(
        raw["audit"], service["audit"], width=selected["plan"]["batch"], clients=clients
    )
    check(
        raw["audit"]["name"] == winner["name"] and not raw["audit"]["rejected"],
        "Sealed queue audit failed",
    )
    launches = ("first", "reuse", "reopen") if clients == 8 else ("first", "reuse")
    for name in launches:
        launch = _record(folder / (name + ".json"))
        health = launch["health"]
        check(
            health["status"] == "ready"
            and health["plan"] == selected["name"]
            and health["release"] == selected["id"]
            and health["clients"] == clients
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


def _verify_single_trials(one):
    """Recalculate the five grouped verification decisions from paired timings."""
    trials = one["verification"]
    check(
        [r["name"] for r in trials] == one["shortlist"] and len(trials) == 5,
        "Missing one-client candidates",
    )
    order = list(range(33, 65))
    rng = random.Random(41 + 219)
    rng.shuffle(order)
    first = {case: j % 2 for j, case in enumerate(order)}
    expected_schedule = []
    for n in range(2):
        rng.shuffle(order)
        for case in order:
            role = "candidate" if (first[case] + n) % 2 else "stock"
            expected_schedule.append((n, case, role))
    for trial in trials:
        plan = Plan.read(trial["plan"])
        pairs = trial["pairs"]
        check(
            plan.name == trial["name"] and plan.batch == 1 and len(pairs) == 64,
            "Wrong candidate",
        )
        check(
            [(p["round"], p["case"], p["first"]) for p in pairs] == expected_schedule,
            "Wrong paired order",
        )
        for role in ("candidate", "stock"):
            totals = trial[role]
            ns = sorted(pair[role]["ns"] for pair in pairs)
            check(
                0 < ns[0]
                and sum(ns) == totals["total_ns"]
                and ns[60] / 1e6 == totals["p95_ms"]
                and max(pair[role]["peak_bytes"] for pair in pairs)
                == totals["peak_mib"] * 2**20
                and totals["peak_mib"] * 2**20 <= 1024 * 2**20,
                "Invalid one-client timing summary",
            )
        a, b = trial["candidate"], trial["stock"]
        check(trial["relative_time"] == a["total_ns"] / b["total_ns"], "Incorrect time ratio")
        expected = []
        if a["p95_ms"] > b["p95_ms"]:
            expected.append("p95_regression")
        if a["total_ns"] > 0.97 * b["total_ns"]:
            expected.append("gain_below_floor")
        check(trial["rejected"] == expected, "Wrong one-client decision")


def verify_load_change(folder, previous):
    """One integration check changed only the declared client count from eight to one."""
    area = folder / "one"
    one = _record(area / "selection.json")
    plan = Plan.read(one["plan"])
    check(
        previous["id"] == one["previous"] != one["id"]
        and one["name"] == plan.name
        and plan.batch == 1
        and previous["service"]["policy"] == policy(8, 5),
        "Wrong client transition",
    )
    for key in ("identity", "policy", "device", "engine", "fingerprint", "model"):
        check(previous[key] == one[key], "The client change must keep the same inputs")
    for key in ("tune", "verify"):
        for stat in ("prompts", "passed", "checked"):
            check(previous[key][stat] == one[key][stat], "Changed selection labels")
    _verify_single_trials(one)
    verify_choice(area, one, clients=1)
    check(
        one["audit"]["confirmation"] == one["audit_check"]
        and one["audit"]["plan"] == one["plan"]
        and not one["audit"]["rejected"]
        and (one["control"] is None) == (plan == Plan()),
        "Wrong plan in one-client audit",
    )
    for stage, n, passed in (("evidence", 64, 54), ("audit_check", 32, 25)):
        check_result = one[stage]
        check(
            check_result["calls"] == check_result["prompts"] == check_result["checks_run"] == n
            and check_result["checks_passed"] == passed
            and len(check_result["score_replays"]) == n
            and sum(t["frames"] for t in check_result["score_replays"])
            == check_result["tokens"]
            and all(
                t["frames"] > 0
                and not t["different_frames"]
                and t["values"] == t["frames"] * 151936
                for t in check_result["score_replays"]
            ),
            "One-client score or task checks failed",
        )
    for kernel in plan.kernels:
        source = area / "kernels" / (kernel.op + ".metal")
        check(
            sha256(source.read_bytes()).hexdigest() == kernel.source_hash
            and any(
                not v.get("rejected") and v["kernel"]["source_hash"] == kernel.source_hash
                for op in one["probes"]
                for v in op["variants"]
                if v.get("kernel")
            ),
            "Missing or changed kernel",
        )
    independent = _record(area / "independent.json")
    check(
        independent["release"] == one["id"]
        and independent == {**_record(folder / "selected.json"), "release": one["id"]},
        "Failed one-client independent load",
    )
    return one["name"]
