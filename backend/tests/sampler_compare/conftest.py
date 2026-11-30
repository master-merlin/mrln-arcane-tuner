"""Shared builders for the sampler comparison's tests: a config, and a world of fakes (a user
database, a dataset, settings, a fake card and host, and the fake trainer and backend as real
child processes)."""
import json
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.core.sampler_compare import facts as facts_module
from app.core.sampler_compare import isolation, matrix, plan, runner
from app.core.sampler_compare.runner import port_taken
from app.core.sampler_compare.telemetry import Card
from app.engine.strategies.timestep_keys import NOISE_SAMPLER_SCHEMA_DEFAULTS, TIMESTEP_SCHEMA_DEFAULTS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_backend  # noqa: E402
import fake_trainer  # noqa: E402

GIB = 2**30
DEFINITION = "moss-image-base"
CONFIG = {
    "version": 1,
    "name": "cmp",
    "reference_job": "job-1",
    "dataset": "Cars",
    "arms": {
        "uniform": {"timestep_sampling": "uniform"},
        "radc": {"timestep_sampling": "radc", "radc_start": 0.9, "radc_end": 0.3},
    },
    "seeds": [42, 43],
    "steps": 2000,
    "validation": {"every": 500, "noise_draws": 4, "holdout_fraction": 0.3, "split_seed": 0},
    "port": 8001,
    "limits": {"temperature_c": 94, "vram_mib": 88000, "free_ram_gib": 1, "stall_minutes": 15,
               "run_minutes": 120, "idle_vram_mib": 20000, "idle_wait_minutes": 30, "power_limit_w": 500},
}
BASE_JOB = {
    "learning_rate": 0.0001,
    "datasets": [{"dataset_name": "Original", "repeats": 1}],
    "timestep_sampling": "logit_normal",
    "logit_normal_mu": 0.3,
}


def _write_json_config(base: dict, path: Path, work_dir: Path, changes: dict) -> Path:
    config = {**json.loads(json.dumps(base)), "work_dir": str(work_dir), **changes}
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def write_config(folder: Path, **changes) -> Path:
    return _write_json_config(CONFIG, folder / "comparison.json", folder / "work", changes)


def write_matrix(folder: Path, **changes) -> Path:
    return _write_json_config(MATRIX, folder / "matrix.json", folder / "matrix", changes)


@pytest.fixture
def make_comparison(tmp_path):
    def make(**changes) -> plan.Comparison:
        return plan.load_comparison(write_config(tmp_path, **changes))

    return make


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def listening_owner(port: int) -> socket.socket:
    """Another server on ``127.0.0.1:port``, bound as a server binds on this platform (address
    reuse exactly when the event loop sets it) and listening; the caller closes it."""
    owner = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if fake_backend.REUSE_ADDRESS:
            owner.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        owner.bind(("127.0.0.1", port))
        owner.listen()
    except BaseException:
        owner.close()
        raise
    return owner


class FakeClock:
    """A clock that moves ``scale`` times faster than the sleeps it is asked for."""

    def __init__(self, scale: float):
        self.now = 0.0
        self.scale = scale

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        time.sleep(min(seconds, 0.02))
        self.now += seconds * self.scale


FAMILY = "moss_image"
# A second registered family and one of its definitions, spelled as the registry spells them (a
# test checks both against it).
FAMILY_2 = "flux3"
DEFINITION_2 = "flux3-image-klein-base"
# A family-seeded arm, the same with the controller on, and a comparison of both against the
# family default.
SEEDED = {"noise_sampler": "band_table", "band_table_seed": "family"}
SEEDED_CONTROLLER = {**SEEDED, "radc_controller_enabled": True}
SEEDED_ARMS = {"family": {}, "seeded": SEEDED, "ctrl": SEEDED_CONTROLLER}
# A family matrix of two families, each with its own reference job (``World.add_job`` adds job-2).
MATRIX = {
    "version": 1,
    "name": "cmp",
    "families": [{"family": FAMILY, "reference_job": "job-1", "dataset": "Cars"},
                 {"family": FAMILY_2, "reference_job": "job-2", "dataset": "Cars"}],
    "arms": SEEDED_ARMS,
    "baseline": "family",
    "seeds": [42, 43],
    "steps": 2000,
    "validation": CONFIG["validation"],
    "port": 8001,
    "limits": CONFIG["limits"],
}


def seed_recipe(context: dict | None, resolutions: list[int] | None = None) -> dict:
    """A family-seeded table's recipe, in the shape ``band_seed.family_band_table`` gives it."""
    context = context or {}
    return {"source": "family", "sampler": "default",
            "resolutions": resolutions or context.get("resolutions") or [1024],
            "bands": context.get("bands") or 8, "steps": context.get("steps") or 2000, "draws_per_step": 4,
            "seed": 0, "latent_frames": 1, "sampler_floor": 0.01, "lift_floor": 0.01}


def fake_facts(definition_id: str, arms: dict, env: dict, context: dict | None = None,
               table: list[float] | None = None, resolutions: list[int] | None = None,
               family: str = FAMILY) -> dict:
    """The facts for a definition that declares nothing: the arm's keys over the schema defaults
    (a noise sampler's over its own); a seeded arm's table is ``table`` (uniform when None), its
    recipe from ``context`` (``resolutions`` in its place when given)."""
    resolved = {}
    for arm, settings in arms.items():
        given = facts_module.canonical_sampler(settings)
        on = given.get("noise_sampler", "off") != "off"
        defaults = NOISE_SAMPLER_SCHEMA_DEFAULTS if on else TIMESTEP_SCHEMA_DEFAULTS
        effective = {**defaults, **given}
        source = {key: "arm" if key in given else "schema" for key in effective}
        resolved[arm] = {"effective": effective, "source": source}
        if plan.SEED_KEY in settings:
            bands = (context or {}).get("bands") or 8
            effective["band_table"] = list(table) if table is not None else [1.0 / bands] * bands
            source["band_table"] = "seed"
            resolved[arm]["band_seed"] = seed_recipe(context, resolutions)
    return {"api_port": int(env["PORT"]), "family": family, "arms": resolved, "hub_paths": []}


class World:
    """The user's side (database, dataset, settings) and the seams the runner is given."""

    def __init__(self, root: Path):
        self.root = root
        self.dataset = root / "user-datasets" / "Cars"
        self.dataset.mkdir(parents=True)
        for i in range(20):
            (self.dataset / f"img{i:02d}.png").write_bytes(f"picture {i}".encode() * 50)
            (self.dataset / f"img{i:02d}.txt").write_text(f"caption {i}", encoding="utf-8")
        self.db = root / "user.db"
        self.settings = root / "settings.json"
        self.settings.write_text(json.dumps({"application": {"backend_port": 8000}}), encoding="utf-8")
        self.base = json.loads(json.dumps(BASE_JOB))
        self.families = {DEFINITION: FAMILY}  # each definition's family, as the facts answer it
        self.jobs: dict[str, tuple[dict, str]] = {}  # job id -> (config, definition id), beside job-1
        self.write_db()
        self.port = free_port()
        self.card = Card(1000, 40.0, 100.0, 500.0)
        self.ram = 50 * GIB
        self.trainer_starts = 0
        self.backend_starts = 0
        self.modes: dict[str, str] = {}
        self.default_mode = "ok"
        self.seed_table: list[float] | None = None  # a seeded arm's table, uniform when None
        self.seed_resolutions: list[int] | None = None  # the recipe's, the context's when None
        self.facts = self.world_facts

    def world_facts(self, definition_id, arms, env, context=None):
        return fake_facts(definition_id, arms, env, context, table=self.seed_table,
                          resolutions=self.seed_resolutions, family=self.families[definition_id])

    def add_job(self, job_id: str, definition_id: str, family: str, **base_changes) -> None:
        """A finished job of ``definition_id`` (of ``family``): the reference job's config with
        ``base_changes``."""
        self.families[definition_id] = family
        self.jobs[job_id] = ({**json.loads(json.dumps(self.base)), **base_changes}, definition_id)
        self.write_db()

    def remove_job(self, job_id: str) -> None:
        del self.jobs[job_id]
        self.write_db()

    def matrix(self, **changes) -> Path:
        """A matrix config file of job-1's and job-2's families on the world's port."""
        changes.setdefault("port", self.port)
        return write_matrix(self.root, **changes)

    def place_matrix(self, path: Path):
        """The matrix of the config at ``path``, every run of each family's comparison placed finished."""
        m = matrix.load_matrix(path)
        for family in m.families:
            if family.comparison is not None:
                self.place_all(family.comparison)
        return m

    def write_db(self, extra_jobs: dict | None = None) -> None:
        self._prepared: list[tuple[plan.Comparison, runner.Prepared]] = []  # the reference job may change
        if self.db.exists():
            self.db.unlink()
        db = sqlite3.connect(self.db)
        db.execute("create table datasets (id text primary key, name text not null unique, path text not null)")
        db.execute("create table job_history (id text primary key, status text, config text, definition_id text)")
        db.execute("insert into datasets values ('d1', 'Cars', ?)", (str(self.dataset),))
        db.execute("insert into datasets values ('d2', 'Other', ?)", (str(self.root / "other"),))
        db.execute("create table media_items (id integer primary key autoincrement, dataset_id text not null, "
                   "rel_path text not null, enabled integer not null default 1)")
        for i in range(20):
            db.execute("insert into media_items (dataset_id, rel_path) values ('d1', ?)", (f"img{i:02d}.png",))
        db.execute("insert into job_history values ('job-1', 'completed', ?, ?)", (json.dumps(self.base), DEFINITION))
        db.execute("insert into job_history values ('job-0', 'running', '{}', ?)", (DEFINITION,))
        for job_id, config in (extra_jobs or {}).items():
            db.execute("insert into job_history values (?, 'completed', ?, ?)", (job_id, json.dumps(config), DEFINITION))
        for job_id, (config, definition_id) in self.jobs.items():
            db.execute("insert into job_history values (?, 'completed', ?, ?)",
                       (job_id, json.dumps(config), definition_id))
        db.commit()
        db.close()

    def set_base(self, **changes) -> None:
        self.base.update(changes)
        self.write_db()

    def disable_image(self, rel_path: str) -> None:
        """The user's live backend switches one picture off, as its UI does; the files stay."""
        db = sqlite3.connect(self.db)
        db.execute("update media_items set enabled=0 where rel_path=?", (rel_path,))
        db.commit()
        db.close()

    def set_settings(self, content: dict) -> None:
        """The user's settings file now holds ``content`` (the prepared runs are read afresh)."""
        self.settings.write_text(json.dumps(content), encoding="utf-8")
        self._prepared = []

    def comparison(self, **changes) -> plan.Comparison:
        changes.setdefault("port", self.port)
        return plan.load_comparison(write_config(self.root, **changes))

    def trainer_argv(self, c, definition_id, config):
        self.trainer_starts += 1
        label = config["lora_name"][len(c.name) + 1:]
        mode = self.modes.get(label, self.default_mode)
        return [sys.executable, str(HERE / "fake_trainer.py"), "--definition_id", definition_id,
                "--config", json.dumps(config), "--mode", mode]

    def backend_argv(self, c):
        self.backend_starts += 1
        return [sys.executable, str(HERE / "fake_backend.py")]

    def seams(self, **overrides):
        values = dict(
            read_card=lambda: self.card,
            available_ram_bytes=lambda: self.ram,
            clock=time.monotonic,
            sleep=time.sleep,
            backend_argv=self.backend_argv,
            trainer_argv=self.trainer_argv,
            port_taken=port_taken,
            facts=self.facts,
            rebuild_masks=lambda target, opacity, env: facts_module.rebuild_masks_in_child(
                target, opacity, env, sys.executable),  # the product's masking code, in a child
            user_db=self.db,
            user_settings=self.settings,
            poll_s=0.05,
        )
        values.update(overrides)
        return runner.Seams(**values)

    def prepared(self, c) -> runner.Prepared:
        """``runner.prepare(c, copy=True)``, once per comparison while the reference job stands."""
        for known, prepared in self._prepared:
            if known == c:
                return prepared
        prepared = runner.prepare(c, self.seams(), copy=True)
        self._prepared.append((c, prepared))
        return prepared

    def place_all(self, c, mode="ok", modes=None, skip=()):
        """Every run of ``c``'s queue placed finished (``modes``: label -> mode), but ``skip``."""
        for arm, seed in plan.queue(c):
            name = plan.label(arm, seed)
            if name not in skip:
                self.place_finished(c, arm, seed, mode=(modes or {}).get(name, mode))

    def place_finished(self, c, arm, seed, mode="ok", accepted=True, stopped_for=None, identity=True):
        """A finished run on disk, as the queue leaves one: run files, its log, identity and verdict."""
        prepared = self.prepared(c)
        name = plan.label(arm, seed)
        requested = prepared.requested[name]
        config = {**requested["config"], **plan.run_names(c, arm, seed)}
        folder = c.work_dir / isolation.DATASET_FOLDER
        fake_trainer.write_run(config, prepared.definition_id, mode, folder, prepared.dataset)
        logs = c.work_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{name}.log").write_text(fake_trainer.applied_seed_line(config, mode) + "\n", encoding="utf-8")
        if identity:
            isolation.write_json(logs / f"{name}.identity.json", requested)
        runner.write_verdict(c, name, accepted, stopped_for)
        return runner.run_dir(c, name, prepared.definition_id)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


@pytest.fixture
def two(world):
    """A world with a second family's finished job, job-2."""
    world.add_job("job-2", DEFINITION_2, FAMILY_2)
    return world


@pytest.fixture(scope="module")
def ran_queue(tmp_path_factory):
    """One whole queue, trained by the fake trainer, for the tests that only read what it left."""
    world = World(tmp_path_factory.mktemp("ran"))
    c = world.comparison()
    return world, c, runner.run_queue(c, world.seams())


_HOLD = ("import sys; sys.path.insert(0, sys.argv[1])\n"
         "from pathlib import Path\n"
         "from app.core.sampler_compare import runner\n"
         "with runner.folder_lock(Path(sys.argv[2]), 'x'):\n"
         "    print('locked', flush=True); sys.stdin.readline()\n")


def hold_lock(folder: Path, cwd: Path) -> subprocess.Popen:
    """A child process holding ``folder``'s lock until ``end``: the lock is reentrant in its own
    process, so a busy folder is only ever another process's."""
    child = subprocess.Popen([sys.executable, "-c", _HOLD, str(plan.BACKEND), str(folder)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, cwd=cwd)
    assert child.stdout.readline().strip() == "locked"
    return child


def end(child: subprocess.Popen) -> None:
    """The child leaves its lock block (an unlock, not a kill: the system frees a killed process's
    lock only some time later) and exits."""
    child.stdin.close()
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=30)
        raise


def tree(folder: Path, keep=None) -> dict:
    """Path -> (bytes, mtime), None for a folder; the held lock file (unreadable on Windows) by its
    size. ``keep(path)``, when given, picks the paths read."""
    def content(p):
        if p.name == runner.LOCK_FILE:
            return p.stat().st_size, p.stat().st_mtime_ns
        return (p.read_bytes(), p.stat().st_mtime_ns) if p.is_file() else None

    if not folder.exists():
        return {}
    return {p.relative_to(folder).as_posix(): content(p) for p in sorted(folder.rglob("*"))
            if keep is None or keep(p)}


def no_children(world: World) -> runner.Seams:
    """The world's seams with every child start refused."""
    def refuse(*args, **kwargs):
        raise AssertionError("a child was started")

    return world.seams(backend_argv=refuse, trainer_argv=refuse)


def started_pids(log: Path, event: str) -> list[int]:
    out = []
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("event") == event:
                out.append(int(record["pid"]))
    return out
