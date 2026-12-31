"""Check every number in the README and the report against the result files.

- results/report_numbers.json must match what the result files give now.
- paper/report.typ must not contain typed numbers, and paper/report.pdf must
  be the current build of it.
- The tables of README.md must be the ones analyse.py makes. Every other
  number in it must be part of a sentence that is rebuilt here from the
  results.

Exits with an error that lists what does not match.
"""

import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse  # noqa: E402
import report  # noqa: E402

# Units and names that hold digits but are not results.
NAMES = ("H1", "H2", "H3", "m/s²")


def claims(n):
    """Every piece of README.md with a number, rebuilt from the results."""
    speed = {
        (r["density"], r["policy"]): r["decisions_per_second"]
        for r in json.loads((report.RESULTS / "speed.json").read_text())[
            "results"
        ]
    }
    hard = n["rss.front_brake"]
    soft = n["rss.rear_brake"]

    def span(condition, forms):
        rates = [n[f"rate.{f}.{condition}"] for f in forms]
        return f"{min(rates, key=float)} to {max(rates, key=float)}"

    density = float(n["density"])
    return [
        f"penalty 100 drove at {n['speed.p100.density_1']} m/s with "
        f"{n['rate.p100.density_1']} collisions per 100 km, the shield used "
        f"in training at {n['speed.sh8.density_1']} m/s with none.",
        f"the penalties of 10 and more had "
        f"{span('density_2', ('p10', 'p30', 'p100'))} collisions per 100 km "
        f"and the constraints {span('density_2', ('c10', 'c2', 'c05'))}.",
        f"it had {n['rate.sh8.noisy']} collisions per 100 km, and "
        f"{n['rate.sh4.noisy']} with its least cautious setting.",
        f"It drove at {n['speed.rules.density_1']} m/s without a collision, "
        f"but had {n['hw.rate.rules']} collisions per 100 km in highway-env.",
        f"Bars are {n['level']} % bootstrap intervals",
        "The collision axis is linear below 1.",
        f"Penalty 100 has {n['rate.p100.density_1']} collisions per 100 km and "
        f"is {n['H1.faster']} m/s faster ({n['H1.faster_ci']}). Penalty 30 "
        f"has {n['rate.p30.density_1']} and is {n['H1.faster_30']} m/s faster "
        f"({n['H1.faster_30_ci']}).",
        f"{n['H2.above']} of {n['H2.total']} increases are clearly above it; "
        f"the constraint with target 0.5 at 1.5 times the density is not "
        f"({n['H2.weak']} more, {n['H2.weak_ci']}).",
        f"{n['H3.slower']} m/s slower ({n['H3.slower_ci']}).",
        f"brakes at most at {soft} m/s² instead of {hard}, it drives at "
        f"{n['speed.sh4.density_1']} m/s",
        f"A {n['lanes']}-lane ring road of {n['length_km']} km. Training "
        f"density is {density:g} cars per km and lane.",
        f"slower (-{n['slower']} m/s²), keep, faster (+{n['faster']} m/s²)",
        f"It decides {n['decision_hz']} times per second. Its top speed is "
        f"{n['v_max']} m/s.",
        f"It sees {n['obs']} values:",
        f"up to {n['view']} m.",
        f"with a headway of {n['rules.headway']} s",
        f"with a penalty of {n['penalties'].replace(' and ', ' or ')}. One "
        f"second at top speed is worth {n['full_speed_second']}.",
        f"at most {n['targets'].replace(' and ', ' or ')} collisions per "
        "100 km.",
        f"a car ahead brakes at most at {hard} m/s² and that a car behind "
        f"brakes at least at {soft} m/s².",
        f"trained with {n['seeds']} seeds for {n['steps_million']} million "
        "decisions",
        "the training density, 0.5, 1.5 and 2 times it",
        f"at training density: {speed[density, 'keep']:,} when the agent "
        f"keeps its speed, {speed[density, 'random']:,} with random actions.",
        "Python 3.10 or newer.",
        f"none in {n['km_min']} to {n['km_max']} km per row.",
        "trained with one penalty (1) and one assumption",
        "The constraint with target 0.5 did not reach its target.",
        f"in {n['shield_share_low']} to {n['shield_share_high']} % of "
        "decisions",
    ]


def digits_left(text):
    text = re.sub(r"per\s+100 km", "", text)  # a unit, maybe over two lines
    for name in NAMES:
        text = text.replace(name, "")
    return [
        line.strip() for line in text.split("\n") if re.search(r"[0-9]", line)
    ]


def check_readme(n, errors):
    text = (ROOT / "README.md").read_text()
    data = analyse.per_seed(
        analyse.read(report.RESULTS / "experiments.csv"),
        ("condition", "method", "shield", "front_brake"),
    )
    transfer = analyse.per_seed(
        analyse.read(report.RESULTS / "transfer.csv"), ("method", "shield")
    )
    block = analyse.results_block(data, transfer)
    if block not in text:
        errors.append("README tables differ from the result files")
    text = text.replace(block, "")
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets
    for claim in claims(n):
        if claim not in text:
            errors.append(f"README does not say: {claim}")
        text = text.replace(claim, "")
    errors += [f"unchecked number in README: {x}" for x in digits_left(text)]


def pdf_text(source):
    import pypdfium2

    pages = pypdfium2.PdfDocument(source)
    return len(pages), [page.get_textpage().get_text_range() for page in pages]


def check_report(errors):
    import typst

    path = ROOT / "paper" / "report.typ"
    body = path.read_text().split("// body")[1]
    body = re.sub(r"\$.*?\$", "", body, flags=re.S)  # formulas
    body = re.sub(r'#v\("[^"]*"\)|results-table\([^\n]*|@\w+', "", body)
    body = re.sub(r"(width|size|clearance): [0-9.]+(pt|em|%)", "", body)
    # Names of settings may be typed, if the setting exists.
    body = re.sub(
        r"([Pp]enalty|penalties of)( of)?\s+(100|10|30|1|3|5)\b", "", body
    )
    body = re.sub(r"target\s+(0\.5|10|2)\b", "", body)
    errors += [f"typed number in report: {x}" for x in digits_left(body)]

    built = io.BytesIO(typst.compile(str(path), root=str(ROOT)))
    pages, text = pdf_text(built)
    if pages != 4:
        errors.append(f"the report has {pages} pages, not 4")
    if text != pdf_text(ROOT / "paper" / "report.pdf")[1]:
        errors.append("paper/report.pdf is out of date: run scripts/report.py")


def check():
    """All mismatches, as a list of messages."""
    errors = []
    n = report.numbers()
    if n != json.loads(report.NUMBERS.read_text()):
        errors.append("results/report_numbers.json is out of date")
    check_readme(n, errors)
    check_report(errors)
    return errors


def main():
    errors = check()
    print("\n".join(errors) or "all numbers match the result files")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
