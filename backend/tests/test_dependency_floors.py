"""LANE-134: the Dependabot bumps, pinned as floors, plus guards for what is held.

Reads the manifests from the repo root (anchored on ``__file__``), offline.
Every failing assertion starts with ``LANE-134: `` so the lane is named in
the output. A missing file is an assertion failure, never a collection error.
"""

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
REQ = "backend/requirements.txt"

# Spec order: accelerate first, so it is the first failure on main.
BACKEND_TAKE = [
    ("accelerate", "1.15.0"),
    ("tzdata", "2026.3"),
    ("idna", "3.20"),
    ("lazy_loader", "0.6"),
    ("lxml", "6.1.3"),
    ("multidict", "6.9.1"),
    ("networkx", "3.7"),
    ("nvidia-ml-py", "13.615.71"),
    ("onnxruntime-gpu", "1.30.0"),
    ("pandas", "3.0.6"),
    ("platformdirs", "4.11.14"),
    ("portalocker", "4.4.0"),
    ("propcache", "0.5.4"),
    ("PyMatting", "1.1.16"),
    ("regex", "2026.9.10"),
    ("rembg", "2.0.85"),
    ("ruff", "0.16.9"),
    ("starlette", "1.7.0"),
    ("tifffile", "2026.9.20"),
    ("timm", "1.0.30"),
    ("urllib3", "2.8.0"),
    ("uvicorn", "0.54.0"),
    ("wcwidth", "0.9.1"),
    ("yarl", "1.25.1"),
]

# LANE-148: re-pinned 22.2.0 -> 22.2.1 and @lucide/angular 1.48.0 -> 1.50.0 (Dependabot PR #46 taken, frontend gate green).
NG = "22.3.4"  # the 22.3 line: its @angular/build resolves a patched vite (Dependabot alert 258)
NG_TOOLING = "22.3.2"  # @angular/build and @angular/cli have their own patch number
FRONTEND_MANIFEST = {
    "@angular/common": NG,
    "@angular/compiler": NG,
    "@angular/core": NG,
    "@angular/forms": NG,
    "@angular/platform-browser": NG,
    "@angular/router": NG,
    "@angular/build": NG_TOOLING,
    "@angular/cli": NG_TOOLING,
    "@angular/compiler-cli": NG,
    "@codemirror/commands": "^6.11.1",
    "@codemirror/state": "^6.7.6",
    "@codemirror/view": "^6.43.15",
    "@lucide/angular": "1.65.0",
    "@playwright/test": "^1.64.1",
    "jsdom": "^30.1.3",
}

# Lock targets: the manifest packages (range prefix stripped) plus the lock-only ones.
FRONTEND_LOCK = {k: v.lstrip("^~") for k, v in FRONTEND_MANIFEST.items()}
FRONTEND_LOCK.update({"postcss": "8.5.32", "undici": "8.12.2", "zod": "4.6.7", "fast-uri": "3.1.9"})  # Dependabot #70 postcss, #65 fast-uri; @angular/cli 22.3.2 pins zod
# ip-address is not a lock target: Dependabot #39 at head 3abbb6aca75e drops its only dependent (express-rate-limit,
# via the Angular 22.2.0 tree), so the package leaves the lock and alert 150 is closed by absence.
# The floor test below still fails if it ever returns below 10.7.2.

TRUFFLEHOG_SHA = "31ce31ee1abbcc7dc8eee5764c17121c3044c8b2"  # LANE-172: v3.99.7, Dependabot #67

# Hard-coded from main at ee1c575a.
HELD_KEEP = {
    "fsspec": "2026.6.0",  # datasets 5.0.1 declares fsspec[http]<=2026.6.0 (pip report, LANE-142)
    "anyio": "4.14.2",  # 4.15.1 needs typing_extensions>=4.16.0, which the sam3 0.1.4 ceiling (<4.16) forbids
    "setuptools": "81.0.0",  # the images' torch 2.11.0 declares setuptools<82 (LANE-140 lifts it)
    # The torch stack: torch-stack.cfg's default set (test_torch_stack holds requirements.txt to it).
    "torch": "2.15.0",
    "torchvision": "0.29.2",
    "torchaudio": "2.11.1",
    "torchao": "0.18.0",
    "diffusers": "0.41.0",  # LANE-149
    "transformers": "5.14.1",
    "peft": "0.20.0",
}
HELD_COMMENTED = {
    "dill": "0.4.1",
    "mpmath": "1.3.0",
    "multiprocess": "0.70.19",
    "numpy": "2.3.5",
    "pydantic_core": "2.46.5",
    "tokenizers": "0.22.2",
    "tqdm": "4.67.1",
    "typing_extensions": "4.15.0",
}


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _read(rel: str) -> str:
    path = REPO / rel
    assert path.is_file(), f"LANE-134: {rel} is missing at {path}"
    return path.read_text(encoding="utf-8")


def _json(rel: str) -> dict:
    try:
        return json.loads(_read(rel))
    except json.JSONDecodeError as exc:
        raise AssertionError(f"LANE-134: {rel} is not valid JSON: {exc}") from exc


def _pins() -> dict[str, tuple[str, str]]:
    """normalised name -> (version, full line) for every ``name==version`` line."""
    out: dict[str, tuple[str, str]] = {}
    for raw in _read(REQ).splitlines():
        code = raw.split("#", 1)[0].split(";", 1)[0].strip()
        m = re.match(
            r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*==\s*(\S+)$", code
        )
        if m:
            out[_norm(m.group(1))] = (m.group(2), raw)
    return out


def _ver(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", text.split("-", 1)[0]))


def _versions_in(lock: dict, name: str) -> list[str]:
    suffix = f"node_modules/{name}"
    return [
        str(info.get("version"))
        for path, info in lock.get("packages", {}).items()
        if path == suffix or path.endswith("/" + suffix)
    ]


def _lock_versions(name: str) -> list[str]:
    return _versions_in(_json("frontend/package-lock.json"), name)


# (package, floor, must_be_present)
SECURITY_FLOORS = (
    ("undici", "8.10.2", True),
    ("ip-address", "10.7.2", False),
    ("source-map-js", "1.2.2", False),  # alert 153, GHSA-68fv-2mgg-jv7q (LANE-148)
    ("vite", "8.3.7", False),  # Dependabot alert 258, GHSA-p4f5-76q4-ffq7
)


def _security_floor_problems(lock: dict) -> list[str]:
    bad = []
    for name, floor, required in SECURITY_FLOORS:
        have = _versions_in(lock, name)
        if not have and required:
            bad.append(f"LANE-134: {name} has no entry in frontend/package-lock.json")
        for v in have:
            if _ver(v) < _ver(floor):
                bad.append(
                    f"LANE-134: {name} {v} in frontend/package-lock.json is below the security floor {floor}"
                )
    return bad


def _libc_problems(lock: dict) -> list[str]:
    """LANE-152: a Linux native binary whose name carries a libc token must keep `libc`.

    npm's checkPlatform reads the field to pick the musl or glibc twin; without it both
    install on every Linux. Name rule: basename ends -gnu / -glibc / -musl, or has the
    -musl- infix. `sass-embedded-linux-{arm,arm64,riscv64,x64}` carry "glibc" with no
    token in the name, so they are not derivable and not pinned here.
    """
    bad = []
    for key, entry in lock.get("packages", {}).items():
        base = key.rsplit("/", 1)[-1]
        if base.endswith("-musl") or "-musl-" in base:
            want = "musl"
        elif base.endswith(("-gnu", "-glibc")):
            want = "glibc"
        else:
            continue
        have = entry.get("libc")
        if have is None:
            bad.append(f"LANE-152: {key} has no libc field (expected {want})")
            continue
        if isinstance(have, str):
            got = [have]
        elif isinstance(have, list) and all(isinstance(i, str) for i in have):
            got = have
        else:
            bad.append(
                f"LANE-152: {key} libc has shape {type(have).__name__} "
                f"(only a str or a list of str is valid, expected {want!r})"
            )
            continue
        if got != [want]:
            bad.append(f"LANE-152: {key} libc is {have!r}, expected {want!r}")
    return bad


def test_frontend_lock_keeps_libc_fields():
    bad = _libc_problems(_json("frontend/package-lock.json"))
    assert not bad, "\n".join(bad)


def test_backend_pins_meet_lane134_floors():
    pins = _pins()
    bad = []
    for name, want in BACKEND_TAKE:
        have = pins.get(_norm(name), ("not pinned ==", ""))[0]
        # A floor, not an equality: later lanes (LANE-163) move these pins up.
        if _ver(have) < _ver(want):
            bad.append(
                f"LANE-134: {name} is pinned {have} in {REQ}; the floor is {want}"
            )
    assert not bad, bad[0] + (
        "\nall mismatches:\n" + "\n".join(bad) if len(bad) > 1 else ""
    )


def test_frontend_manifest_matches_lane134_targets():
    pkg = _json("frontend/package.json")
    have_all = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    bad = [
        f"LANE-134: {n} is {have_all.get(n, 'absent')} in frontend/package.json; the target is {want}"
        for n, want in FRONTEND_MANIFEST.items()
        if have_all.get(n) != want
    ]
    assert not bad, bad[0] + (
        "\nall mismatches:\n" + "\n".join(bad) if len(bad) > 1 else ""
    )


def test_frontend_lock_matches_lane134_targets():
    bad = []
    for name, want in FRONTEND_LOCK.items():
        have = _lock_versions(name)
        if not have or any(v != want for v in have):
            bad.append(
                f"LANE-134: {name} resolves {have or 'nothing'} in frontend/package-lock.json; the target is {want}"
            )
    assert not bad, bad[0] + (
        "\nall mismatches:\n" + "\n".join(bad) if len(bad) > 1 else ""
    )


def test_frontend_lock_meets_security_floors():
    bad = _security_floor_problems(_json("frontend/package-lock.json"))
    assert not bad, "\n".join(bad)


def _fake_lock(ip_address: str | None) -> dict:
    pkgs = {"node_modules/undici": {"version": "8.11.2"}}
    if ip_address is not None:
        pkgs["node_modules/ip-address"] = {"version": ip_address}
    return {"packages": pkgs}


def test_security_floor_rejects_ip_address_10_7_1():
    # alert 150 is fixed only from 10.7.2; 10.7.1 must fail, absence and 10.7.2 must pass.
    bad = _security_floor_problems(_fake_lock("10.7.1"))
    assert bad and bad[0].startswith("LANE-134"), bad
    assert not _security_floor_problems(_fake_lock(None))
    assert not _security_floor_problems(_fake_lock("10.7.2"))


def test_security_floor_rejects_source_map_js_1_2_1():
    # alert 153 is fixed only from 1.2.2; 1.2.1 must be refused naming the package.
    lock = _fake_lock(None)
    lock["packages"]["node_modules/source-map-js"] = {"version": "1.2.1"}
    bad = _security_floor_problems(lock)
    assert bad and "source-map-js" in bad[0], bad
    lock["packages"]["node_modules/source-map-js"] = {"version": "1.2.2"}
    assert not _security_floor_problems(lock)


def test_security_floor_rejects_vite_8_3_6():
    # Dependabot alert 258 is fixed only from 8.3.7, and every copy in the lock counts.
    lock = _fake_lock(None)
    assert not _security_floor_problems(lock)
    lock["packages"]["node_modules/vite"] = {"version": "8.3.6"}
    bad = _security_floor_problems(lock)
    assert bad and "vite 8.3.6" in bad[0], bad
    for fixed in ("8.3.7", "8.3.8"):
        lock["packages"]["node_modules/vite"] = {"version": fixed}
        assert not _security_floor_problems(lock)
    lock["packages"]["node_modules/x/node_modules/vite"] = {"version": "8.3.5"}
    bad = _security_floor_problems(lock)
    assert bad and "vite 8.3.5" in bad[0], bad


def _resolved(packages: dict, start: str, name: str) -> str | None:
    """The version Node gives the package at `start` when it asks for `name`: its own node_modules first, then each parent's."""
    while True:
        hit = packages.get(f"{start}/node_modules/{name}" if start else f"node_modules/{name}")
        if hit or not start:
            return hit["version"] if hit else None
        start = start.rpartition("/node_modules/")[0]


def _chokidar_mismatches(packages: dict) -> list[str]:
    bad = []
    for path, meta in packages.items():
        want = meta.get("dependencies", {}).get("chokidar") or meta.get("peerDependencies", {}).get("chokidar")
        got = _resolved(packages, path, "chokidar") if want else None
        if got and _ver(got)[0] != _ver(want.lstrip("^~"))[0]:
            bad.append(f"{path} wants chokidar {want}, gets {got}")
    return bad


def test_frontend_lock_gives_each_tool_its_chokidar_major():
    # A forced resolve once left the Angular tools on the file watcher of sass, one major behind; npm only warns.
    fake = {
        "node_modules/chokidar": {"version": "5.0.0"},
        "node_modules/a": {"peerDependencies": {"chokidar": "^6.0.0"}},
        "node_modules/b": {"dependencies": {"chokidar": "^6.0.0"}},
        "node_modules/b/node_modules/chokidar": {"version": "6.0.1"},
    }
    assert _chokidar_mismatches(fake) == ["node_modules/a wants chokidar ^6.0.0, gets 5.0.0"]
    packages = json.loads(_read("frontend/package-lock.json"))["packages"]
    assert any("chokidar" in m.get("peerDependencies", {}) for m in packages.values())
    assert _chokidar_mismatches(packages) == []


def test_trufflehog_action_is_v3_97_9():
    text = _read(".github/workflows/gate.yml")
    want = f"trufflesecurity/trufflehog@{TRUFFLEHOG_SHA}"
    assert want in text, (
        f"LANE-134: .github/workflows/gate.yml does not reference {want} (v3.97.9)"
    )


def test_held_pins_stay_put():
    pins = _pins()
    bad = []
    for name, want in {**HELD_KEEP, **HELD_COMMENTED}.items():
        have, line = pins.get(_norm(name), ("absent", ""))
        if have != want:
            bad.append(f"LANE-134: held pin {name} is {have}; it must stay {want}")
        elif name in HELD_COMMENTED and "# HELD" not in line:
            bad.append(f"LANE-134: {name} lost its '# HELD' comment")
    assert not bad, "\n".join(bad)


def test_datasets_floor_closes_alert_152():
    pins = _pins()
    have = pins.get("datasets", ("absent", ""))[0]
    assert have != "absent" and _ver(have) >= (5, 0, 1), (
        f"LANE-142: datasets is {have} in backend/requirements.txt; the floor is "
        "5.0.1 (Dependabot alert 152, GHSA-379c-qx7v-6h59), PR #45 superseded"
    )
    # datasets 5.0.1 declares dill<0.4.2, multiprocess<0.70.20, fsspec[http]<=2026.6.0.
    for name, want in {
        "dill": "0.4.1",
        "multiprocess": "0.70.19",
        "fsspec": "2026.6.0",
    }.items():
        got = pins.get(name, ("absent", ""))[0]
        assert got == want, (
            f"LANE-142: {name} is {got} in backend/requirements.txt; "
            f"datasets 5.0.1 lifts the hold to {want}"
        )


def _ver(text: str) -> tuple[int, ...]:
    """Leading numeric release tuple of a version string ('5.0.3' -> (5, 0, 3))."""
    m = re.match(r"^\d+(?:\.\d+)*", text.strip())
    assert m, f"LANE-136: cannot parse version {text!r}"
    return tuple(int(p) for p in m.group(0).split("."))


def test_vitest_major_floor():
    pkg = _json("frontend/package.json")
    dev = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    rng = str(dev.get("vitest", ""))
    lock = _json("frontend/package-lock.json")["packages"]
    have = str(lock.get("node_modules/vitest", {}).get("version", "0"))
    assert rng.startswith("^5.") and _ver(have) >= (5, 0, 3), (
        f"LANE-136: vitest is {rng} in frontend/package.json; the floor is ^5 "
        "(5.0.3 in the lock), PR #31 superseded"
    )
    stale = {
        k: v.get("version")
        for k, v in lock.items()
        if re.fullmatch(r"node_modules/@vitest/[^/]+", k) and _ver(str(v.get("version", "0")))[0] != 5
    }
    assert not stale, f"LANE-136: @vitest/* entries not at major 5 in the lock: {stale}"


_COMPARATOR = re.compile(r"(>=|<=|>|<|=)?\s*(\d+(?:\.\d+)*)")


def _angular_ts_range_admits_7(rng: str) -> str | None:
    """The first '||' alternative of an npm range that admits any TypeScript 7.x, else None.

    Fails closed: an alternative with no '<'/'<=' upper bound, or one that cannot be parsed,
    counts as admitting 7. '<7', '<7.0' and '<7.0.0' do not admit 7; '<=7.0.0' does.
    """
    for alt in rng.split("||"):
        alt = alt.strip()
        tokens = re.findall(r"(?:[<>]=?|=)?\s*[^\s<>=]+", alt)
        parsed = [_COMPARATOR.fullmatch(t.strip()) for t in tokens]
        if not tokens or any(m is None for m in parsed):
            return alt or rng  # unparseable: fail closed
        bounds = []  # one bool per upper bound: does it still admit 7?
        for m in parsed:
            op, ver = m.group(1), (_ver(m.group(2)) + (0, 0))[:3]
            if op == "<":
                bounds.append(ver > (7, 0, 0))
            elif op == "<=":
                bounds.append(ver >= (7, 0, 0))
        # the alternative is the intersection of its comparators: it admits 7 only when
        # every upper bound does (or when it has none)
        if all(bounds):
            return alt
    return None


def test_typescript_held_under_angular_range():
    pkg = _json("frontend/package.json")
    dev = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    ng = _json("frontend/package-lock.json")["packages"]["node_modules/@angular/build"]
    rng = str(ng.get("peerDependencies", {}).get("typescript", ""))
    offending = _angular_ts_range_admits_7(rng)
    msg = (
        f"LANE-136: typescript stays ~6.x while @angular/build {ng.get('version')} "
        f"declares typescript {rng!r} (PR #30 closed); revisit when Angular widens the range"
        f"; alternative admitting 7: {offending!r}"
    )
    assert str(dev.get("typescript", "")).startswith("~6."), msg
    assert offending is None, msg


def test_ts_range_helper_current_range():
    assert _angular_ts_range_admits_7(">=6.0 <6.1") is None


def test_ts_range_helper_widened_bound():
    assert _angular_ts_range_admits_7(">=6.0 <7.1") is not None


def test_ts_range_helper_union_admits_7():
    assert _angular_ts_range_admits_7(">=6.0 <6.1 || >=7.0 <7.1") is not None


def test_ts_range_helper_no_upper_bound():
    assert _angular_ts_range_admits_7(">=6.0") is not None


def test_ts_range_helper_exact_7_bound():
    assert _angular_ts_range_admits_7(">=6.0 <7") is None


def test_source_map_js_floor_closes_alert_153():
    have = _lock_versions("source-map-js")
    assert have and _ver(have[0]) >= (1, 2, 2), (
        f"LANE-148: source-map-js is {have[0] if have else 'absent'} in frontend/package-lock.json; "
        "the floor is 1.2.2 (Dependabot alert 153, GHSA-68fv-2mgg-jv7q), PR #48 superseded"
    )
    assert len(have) == 1, (
        f"LANE-148: source-map-js resolves {have} in frontend/package-lock.json; expected one entry"
    )


def test_lock_libc_guard_names_stripped_entries():
    assert "_libc_problems" in globals(), "LANE-152: test_dependency_floors.py has no lock libc guard (_libc_problems): a frontend/package-lock.json that drops the libc field of a Linux platform binary passes the suite"
    import copy

    def _pinned(lock: dict) -> list[str]:
        # name rule: basename ends in -gnu / -glibc / -musl, or carries the -musl- infix
        out = []
        for key in lock["packages"]:
            base = key.rsplit("/", 1)[-1]
            if base.endswith(("-gnu", "-glibc", "-musl")) or "-musl-" in base:
                out.append(key)
        return out

    real = _json("frontend/package-lock.json")
    assert _libc_problems(real) == []

    stripped = copy.deepcopy(real)
    for entry in stripped["packages"].values():
        entry.pop("libc", None)
    pinned = _pinned(stripped)
    assert pinned
    bad = _libc_problems(stripped)
    assert len(bad) == len(pinned), (len(bad), len(pinned))
    for msg in bad:
        assert msg.startswith("LANE-152") and "libc" in msg, msg
    for key in pinned:
        assert any(key in msg for msg in bad), key

    wrong = copy.deepcopy(real)
    musl_key = next(k for k in _pinned(real) if k.endswith("-musl"))
    wrong["packages"][musl_key]["libc"] = ["glibc"]
    bad = _libc_problems(wrong)
    assert len(bad) == 1 and musl_key in bad[0], bad

    wrong_str = copy.deepcopy(real)
    sass = next(k for k in real["packages"] if k.endswith("sass-embedded-linux-musl-x64"))
    wrong_str["packages"][sass]["libc"] = "glibc"
    bad = _libc_problems(wrong_str)
    assert len(bad) == 1 and sass in bad[0], bad

    objshape = copy.deepcopy(real)
    watcher = "node_modules/@parcel/watcher-linux-x64-musl"
    assert watcher in objshape["packages"]
    objshape["packages"][watcher]["libc"] = {"musl": True}
    bad = _libc_problems(objshape)
    assert len(bad) == 1 and watcher in bad[0] and bad[0].startswith("LANE-152"), bad

    numshape = copy.deepcopy(real)
    gnu = next(k for k in _pinned(real) if k.endswith("-gnu"))
    numshape["packages"][gnu]["libc"] = 1
    bad = _libc_problems(numshape)
    assert len(bad) == 1 and gnu in bad[0] and bad[0].startswith("LANE-152"), bad


# ---------------------------------------------------------------------------
# LANE-163: Dependabot 2026-10-14 (PRs #50-#56).
# One producer of each floor: these tables. Older lanes' rows above stay untouched.
# ---------------------------------------------------------------------------

# (package, floor, PR); protobuf first so it is the first failure on main.
L163_BACKEND_TAKE = [
    ("protobuf", "7.36.2", "#53"),
    ("filelock", "4.1.0", "#54"),
    ("zipp", "4.1.1", "#55"),
    ("multidict", "7.1.0", "#56"),
    ("aiohttp", "3.14.5", "#52, unlocks #56: 3.14.3 declares multidict<7.0"),
    ("charset-normalizer", "3.5.2", "#52"),
    ("hf-xet", "1.7.0", "#52"),
    ("imageio", "2.38.1", "#52"),
    ("iniconfig", "2.3.1", "#52"),
    ("json5", "0.17.3", "#52"),
    ("llvmlite", "0.50.0", "#52, pair with numba 0.68.0"),
    ("numba", "0.68.0", "#52, pair with llvmlite 0.50.0"),
    ("onnxruntime-gpu", "1.31.0", "#52"),
    ("platformdirs", "4.12.4", "#52"),
    ("regex", "2026.9.29", "#52"),
    ("ruff", "0.17.0", "#52"),
    ("typer", "0.27.3", "#52"),
    ("tzdata", "2026.5", "#52"),
    ("wcwidth", "0.9.2", "#52"),
    ("websockets", "17.2", "#52"),
    ("fastapi", "0.143.0", "#52, taken on the user's word (record 3f4ec0f9)"),
    ("opentelemetry-api", "1.44.0", "fastapi 0.143.0's new hard dependency (D3, the user's word); floor from its metadata"),
]

# Held at exactly this version; the second field is the named ceiling (research report
# .agent/workdir/lane-163/research-dependabot-2026-10-14.md, PR #52 table).
L163_BACKEND_HOLD = {
    "anyio": ("4.14.2", "4.15.1 needs typing_extensions>=4.16; sam3 0.1.4 declares <4.16"),
    "datasets": ("5.0.1", "5.1.0 needs pyarrow>=24 (pinned 23.0.1) and fsspec<=2026.7.0"),
    "fsspec": ("2026.6.0", "datasets declares fsspec[http]<=2026.6.0"),
    "mpmath": ("1.3.0", "sympy 1.14.0 declares mpmath<1.4"),
    "numpy": ("2.3.5", "sam3 0.1.4 declares numpy<2.4.0"),
    "peft": ("0.20.0", "the user holds peft (LANE-134 Q1.2, ARCHITECTURE D8)"),
    "pydantic": ("2.13.5", "2.14.0 needs typing-extensions>=4.16 (sam3 ceiling) and pydantic-core 2.50.0"),
    "pydantic_core": ("2.46.5", "pydantic 2.13.5 declares pydantic-core==2.46.5"),
    "tokenizers": ("0.22.2", "transformers 5.14.1 declares tokenizers<=0.23.0"),
    "tqdm": ("4.67.1", "sam3 0.1.4 declares tqdm<4.68.0"),
    "typing_extensions": ("4.15.0", "sam3 0.1.4 declares typing_extensions<4.16.0"),
}

L163_NG = "22.3.4"  # Dependabot alert 258 moves the exact values; the floors below stay
L163_FRONTEND_MANIFEST = {
    **{
        k: L163_NG
        for k in (
            "@angular/common",
            "@angular/compiler",
            "@angular/core",
            "@angular/forms",
            "@angular/platform-browser",
            "@angular/router",
            "@angular/compiler-cli",
        )
    },
    "@angular/build": "22.3.2",
    "@angular/cli": "22.3.2",
    "@codemirror/language": "^6.13.1",
    "@codemirror/view": "^6.43.15",
    "@lucide/angular": "1.65.0",
    "@playwright/test": "^1.64.1",
    "jsdom": "^30.1.3",
}
# postcss is lock-only (not a manifest dependency of the app).
L163_FRONTEND_LOCK_ONLY = {"postcss": "8.5.29"}

# Dependabot #67: the sha of tag v3.99.7 (verified with git ls-remote).
L163_TRUFFLEHOG_SHA = "31ce31ee1abbcc7dc8eee5764c17121c3044c8b2"

L163_SPM_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "spm_tiny.model"


def test_lane_163_dependabot_2026_10_14_floors():
    problems: list[str] = []
    pins = _pins()
    for name, floor, pr in L163_BACKEND_TAKE:
        have = pins.get(_norm(name), ("absent", ""))[0]
        if have == "absent" or _ver(have) < _ver(floor):
            problems.append(
                f"LANE-163: {name} is {have} in {REQ}; the floor is {floor} "
                f"(Dependabot PR {pr})"
            )
    for name, (want, ceiling) in L163_BACKEND_HOLD.items():
        have = pins.get(_norm(name), ("absent", ""))[0]
        if have != want:
            problems.append(
                f"LANE-163: held pin {name} is {have}; it must stay {want} ({ceiling})"
            )

    pkg = _json("frontend/package.json")
    deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
    for name, want in L163_FRONTEND_MANIFEST.items():
        if deps.get(name) != want:
            problems.append(
                f"LANE-163: frontend/package.json {name} is {deps.get(name)}; "
                f"it must be {want} (Dependabot PR #51)"
            )
        floor = want.lstrip("^~")
        got = _lock_versions(name)
        if not got or any(_ver(v) < _ver(floor) for v in got):
            problems.append(
                f"LANE-163: frontend/package-lock.json {name} is {got}; "
                f"the floor is {floor} (Dependabot PR #51)"
            )
    for name, floor in L163_FRONTEND_LOCK_ONLY.items():
        got = _lock_versions(name)
        if not got or any(_ver(v) < _ver(floor) for v in got):
            problems.append(
                f"LANE-163: frontend/package-lock.json {name} is {got}; "
                f"the floor is {floor} (Dependabot PR #51)"
            )

    want = f"trufflesecurity/trufflehog@{L163_TRUFFLEHOG_SHA}"
    if want not in _read(".github/workflows/gate.yml"):
        problems.append(
            f"LANE-163: .github/workflows/gate.yml does not reference {want} "
            "(v3.99.7, Dependabot PR #67)"
        )
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------------------
# LANE-172: the Dependabot PRs of 2026-10-19 to 2026-11-02.
# ---------------------------------------------------------------------------

# (package, floor, PR)
L172_BACKEND_TAKE = [
    ("MarkupSafe", "3.0.4", "#59"),
    ("rpds-py", "2026.9.1", "#61"),
    ("certifi", "2026.10.23", "#71"),
    ("fastapi", "0.162.0", "#71"),
    ("filelock", "4.2.4", "#71, supersedes #64"),
    ("hf-xet", "1.8.0", "#71"),
    ("imageio-ffmpeg", "0.7.0", "#71"),
    ("multidict", "7.2.1", "#71"),
    ("numba", "0.68.1", "#71"),
    ("opentelemetry-api", "1.45.2", "#71"),
    ("onnxruntime-gpu", "1.31.1", "#71"),
    ("pandas", "3.1.0", "#71"),
    ("platformdirs", "4.14.0", "#71"),
    ("pluggy", "1.7.0", "#71"),
    ("portalocker", "4.4.2", "#71"),
    ("pytest-asyncio", "1.4.1", "#71"),
    ("ruff", "0.17.3", "#71"),
    ("scenedetect", "0.7.2", "#71"),
    ("starlette", "1.10.0", "#71"),
    ("tifffile", "2026.10.15", "#71"),
    ("tzdata", "2026.6", "#71"),
    ("wcwidth", "0.9.4", "#71"),
    ("websockets", "17.4", "#71"),
    ("zipp", "4.1.2", "#71"),
    ("pillow", "13.0.0", "#63"),
    ("rembg", "2.0.86", "#71, unlocks #63: 2.0.85 declares pillow<13"),
]

# 11 of #71 are the existing table, each ceiling still standing; pytest, #60 and #62 join it.
L172_BACKEND_HOLD = {
    **L163_BACKEND_HOLD,
    "pytorch_optimizer": (
        "3.10.1",
        "#62: Shampoo's inverse root moves to 2 * order, which changes training under saved "
        "settings; SophiaH now takes the trainer's own estimate, not retested on 4.0.0",
    ),
    "pytest": (
        "9.1.1",
        "#71: 9.2.0 keeps a node's id in _id, and pytest-xdist 3.8.0 (the newest) tags a "
        "group by writing item._nodeid, so xdist_group silently stops grouping",
    ),
    "huggingface-hub": (
        "1.33.0",
        "#60: diffusers 0.41.0, transformers 5.14.1, datasets 5.0.1, sam3 0.1.4 and "
        "tokenizers 0.22.2 declare huggingface-hub<2.0",
    ),
}


def test_lane_172_dependabot_2026_11_floors():
    problems: list[str] = []
    pins = _pins()
    for name, floor, pr in L172_BACKEND_TAKE:
        have = pins.get(_norm(name), ("absent", ""))[0]
        if have == "absent" or _ver(have) < _ver(floor):
            problems.append(
                f"LANE-172: {name} is {have} in {REQ}; the floor is {floor} "
                f"(Dependabot PR {pr})"
            )
    for name, (want, ceiling) in L172_BACKEND_HOLD.items():
        have = pins.get(_norm(name), ("absent", ""))[0]
        if have != want:
            problems.append(
                f"LANE-172: held pin {name} is {have}; it must stay {want} ({ceiling})"
            )
    if '"ruff==0.17.3"' not in _read(".github/workflows/gate.yml"):
        problems.append("LANE-172: .github/workflows/gate.yml must lint with the pinned ruff==0.17.3")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "AVIF"])
def test_lane_172_pil_round_trips_each_format(fmt, tmp_path):
    """AVIF comes from pillow-avif-plugin, whose own pin has to work with pillow's."""
    if fmt == "AVIF":
        import pillow_avif  # noqa: F401
    from PIL import Image

    path = tmp_path / f"a.{fmt.lower()}"
    Image.new("RGB", (32, 16), "red").save(path, format=fmt)
    with Image.open(path) as back:
        assert back.format == fmt
        assert back.size == (32, 16)
        red, green, blue = back.convert("RGB").getpixel((8, 8))
        assert red > 200 and green < 60 and blue < 60


def test_lane_163_protobuf7_sentencepiece_conversion_loads():
    # (1) the floor, so this fails on main's 5.29.6 in its call phase.
    import google.protobuf as pb

    assert pb.__version__ == "7.36.2", (
        f"LANE-163: protobuf is {pb.__version__}; the floor is 7.36.2 (Dependabot PR #53)"
    )
    # (2) transformers' runtime-selected model_pb2 (sentencepiece's upb-style module on
    # this stack). Never import transformers' legacy sentencepiece_model_pb2 here: it
    # raises "Descriptors cannot be created directly" on protobuf>=4.
    from transformers.convert_slow_tokenizer import import_protobuf

    model_pb2 = import_protobuf()
    assert hasattr(model_pb2, "ModelProto"), (
        "LANE-163: import_protobuf() returned a module without ModelProto"
    )
    # (3) parse the committed 16-piece unigram fixture.
    assert L163_SPM_FIXTURE.is_file(), f"LANE-163: fixture missing at {L163_SPM_FIXTURE}"
    proto = model_pb2.ModelProto()
    proto.ParseFromString(L163_SPM_FIXTURE.read_bytes())
    assert proto.pieces[0].piece == "<unk>" and len(proto.pieces) == 16, (
        f"LANE-163: fixture parsed to {len(proto.pieces)} pieces, first "
        f"{proto.pieces[0].piece!r}"
    )
    # (4) sentencepiece itself loads the same file.
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(model_file=str(L163_SPM_FIXTURE))
    assert sp.GetPieceSize() == 16, f"LANE-163: GetPieceSize() is {sp.GetPieceSize()}"
