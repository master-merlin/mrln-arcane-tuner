# Training

The Training screen is where a curated dataset and a saved way of working
turn into a queued job. It assumes you already have a dataset you trust (see
[`docs/datasets-guide.md`](datasets-guide.md)) and, ideally, a template for
this client and model already set up in a project (see
[`docs/projects-guide.md`](projects-guide.md) and
[`docs/templates-guide.md`](templates-guide.md)) — the Training screen is also
where those training templates get created and edited in the first place.
If you just want to fire off a run without touring the full form, a project's
**Quick Train** tab does the same job in three clicks — see the Projects
guide's Quick Train section; this page covers the full form it can hand off
to.

## What you can actually do with it

- Pick a model **family and definition**, apply a saved **training
  template** for it, and see every downstream field (LoRA parameters,
  optimizer, VRAM knobs, sampling) update to match.
- Attach one or more project-scoped **datasets** as training concepts, each
  with its own caption prefix, caption-dropout rate, repeat count and
  masking behavior — a single run can train on several datasets with
  different weighting.
- Read a **live VRAM estimate**, calibrated from your own past runs once
  you have some, before you queue anything — including a peak/available bar,
  a per-component breakdown, and any warnings the engine has about your
  configuration.
- Turn on **Adaptive Layer Targeting** so the run itself narrows which LoRA
  modules keep learning as training progresses, without hand-picking layers.
- Fine-tune training dynamics, LoRA rank/alpha, the optimizer, quantization,
  block-swap offloading, and sampling previews — every field the model's own
  schema declares, grouped and labeled exactly as the form shows them.
- Queue the run with **Start Training Session**, then track it on the Jobs
  screen.

## The shape of the screen

Three columns: a left **table of contents** that jumps to each schema-driven
group and tracks which one you're scrolled to (Template Selection is a fixed
card above the groups, not a TOC entry itself; a group like Expert Features
or Video Settings appears in the TOC only when the current model definition
declares fields for it); a center **form** built
from the model definition's own schema — every model family declares the
same base schema plus family-specific fields, so the form is identical in
structure across families and only its options and defaults change; and a
right **Estimate rail** with the live VRAM report. The launch bar sits above
the form and stays pinned to the bottom edge of the viewport as you scroll,
carrying a compact echo of wall time and peak VRAM plus the **Start Training
Session** button — reachable without scrolling back up — and, if any section
has an invalid field, a count with a jump-to-first-invalid shortcut.

![Training screen — TOC, Model Selection, Template Selection and the Estimate rail](images/training-screen-overview.png)

## Set up the run

### Template Selection

The first card on the form. The **Settings template** dropdown applies any
training template for the currently selected model definition — factory
defaults marked `(Default)`, or one of your own project/global templates.
**Clone as New Template**, **Rename** and **Delete** work exactly as on the
`/templates` screen (rename/delete are disabled on a default template);
editing a non-default template's fields autosaves as you type, and editing a
default template instead creates (or reuses) a per-definition "Default by
User" copy scoped to the current project, so the factory template itself is
never overwritten. **Export** and **Import** move a single training template
as a `.template.zip` without leaving the form. See
[`docs/templates-guide.md`](templates-guide.md) for the full template system
— branching, the `/templates` library, and import plans.

### Model Selection

Choose the **family** and, once a family is picked, the **definition** — the
concrete checkpoint from that family's YAML. A family is an architecture with
its own loader, driver, trainer, sampler and saver; a definition is one
shipped checkpoint of it. The dropdown only enumerates definitions that have
cleared their availability gate; the Server screen's model count includes
gated ones too (currently two of the three MiniMax H3 definitions — text-to-
video+audio is offered, first/last-frame-to-video and reference-to-video are
not), so it will read higher than what you can actually pick here. Also on
this card: the
**quantization backend** and **quantization** level for the base model, and
the same pair for the text encoder — quantizing either trades reduced weight
memory for compute and fidelity effects that vary by backend and model, and
can speed up training on newer GPUs at some levels. There's no general
benchmark backing a single "right" level across families; compare a couple
of samples and the wall-time/VRAM estimate for your own definition rather
than assuming a universal win. A badge next to the model name flags a
**Unified Transformer** architecture (different VRAM characteristics than a
diffusion model) and, when the model's weights come from a local path
instead of the Hub, a **LOCAL**/**SAFETENSORS**/**OFFLINE** chip.

## Tune what this run needs

Below Model Selection and the VRAM Budget card, the rest of the form is
generated from the schema in the same grouping the form shows. A field or
whole group described here can be absent for a given definition — video
controls, dual-expert settings, joint-audio training, masking and paired
control-image fields only appear when the selected definition's own
capabilities declare them, so an image-only definition simply won't show
Video Settings at all.

- **General Settings** — the dataset rows this run trains on (one per
  attached dataset, scoped to the current project when you're inside one):
  a **caption prefix**, **caption dropout rate** (the chance a caption is
  dropped entirely, training the unconditioned examples that a CFG-capable
  inference workflow needs — whether and how CFG is actually applied is up
  to the family and sampler, not this setting), a **repeat count** (changes
  how often this dataset's samples are drawn relative to the others in the
  same run — a relative sampling frequency, not a normalized weight),
  caption toggles (use captions at all, and whether to prefer the
  model-aware caption variant), and masking toggles (include masked
  variants, optionally regenerating them with a chosen opacity and a minimum
  probability of keeping the original) — multiple datasets can be attached
  to the same run; this is the same picker documented from the dataset side
  in the Datasets guide's "Move on" section. Also on this card: LoRA
  filename (**LoRA Prefix** / **Suffix** / **Name**, the name field
  supporting `{placeholder}` substitution), a global trigger word, output
  directory, and data toggles (latent caching, horizontal/vertical flip
  augmentation).
- **Training Dynamics** — max steps, batch size, gradient accumulation,
  gradient checkpointing (VRAM for speed), checkpoint cadence and how many to
  keep, resume-from-checkpoint with cache re-use toggles, target
  **resolutions** for bucketing, and **bucketing mode** (`kohya`: one bucket
  per image; `multi`: an image appears in every qualifying bucket for more
  latent diversity), and **timestep sampling strategy** — including `radc`
  (see below).
- **LoRA Parameters** — **network rank** (adapter capacity), **network
  alpha** (scaling factor), whether to train the text encoder alongside the
  main model, and a **target layers** picker for training only specific
  transformer blocks.
- **Optimizer Settings** — the optimizer algorithm (AdamW/AdamW8bit, Prodigy,
  ProdigyPlusSF, Lion, Adafactor, StableAdamW, SophiaH/SophiaG, Shampoo,
  RAdam, AdEMAMix), learning rate, weight decay, and the LR schedule.
- **Expert Features** — advanced knobs specific to whichever optimizer is
  selected (e.g. ProdigyPlusSF's cautious-update/OrthoGrad/FOCUS/SPEED
  toggles, Sophia's Hessian sampling settings, Adafactor's relative-step
  behavior) — only the fields relevant to the chosen optimizer are shown.
- **Advanced Engine** — collapsed by default; EMA (with its decay rate),
  `min_snr_gamma`, noise offset, VAE/text-encoder offloading and unloading,
  the minimum-free-VRAM fraction the sampler waits for before it will run,
  and the Adaptive Layer Targeting card (below).
- **Video Settings** — shown only for video-capable definitions: frame rate,
  frame count, frame stride, sliding-window/temporal-coverage controls for
  long clips, first-frame-conditioning probability, MoE expert-swap settings
  where the family has dual experts, and audio training toggles for
  families that support joint audio.
- **Keyframe Marker** (LTX 2.5 only) — marks the first latent frame as a
  keyframe, so the model applies its own keyframe embedding in training and
  in the preview samples. Leave it off unless you will run the LoRA where the
  marker is applied: the regular diffusers pipelines and most ComfyUI graphs
  do not apply it (the DFR pipeline does), so a LoRA trained with it on can
  look different there than in your previews. It is off by default and other
  definitions do not show it.
- **Sampling** — the sample prompts and their cadence (every N steps, skip
  the first N), inference steps, guidance scale, and seed used for the
  periodic preview images shown while a job runs.

Each section header shows a live one-line summary (e.g. LoRA rank/alpha, step
count and batch size, optimizer and LR) and an OK/attention chip, so you can
see a section's state without opening it.

### VRAM Budget

Sits right under Model Selection, before the schema-driven groups, because it
reads from the live estimate rather than from form fields directly. It
carries the same peak-VRAM hero tile as the right-hand rail plus an
**Advanced** panel for **block swapping** — moving a percentage of
transformer blocks to CPU between steps to trade speed for VRAM headroom, at
a granularity finer than the model-level quantization above.

### Adaptive Layer Targeting

![Adaptive Layer Targeting card, expanded — preset, warm-up, energy kept, floor, heat smoothing and action knobs on a Balanced (custom) preset](images/training-adaptive-targeting-card.png)

A full-width card inside Advanced Engine (collapsed by default — expand the
group to reach it), enabled by its own toggle. Periodically measures which
LoRA modules are still moving (an EMA-smoothed norm of each module's
effective weight change) and either **freezes** the cold ones in place or
**rebuilds** the adapter — checkpointing and relaunching the same job with
the optimizer rebuilt over only the parameters still active, which frees the
optimizer state of the parameters it dropped (on dual-expert families —
WAN 2.2, Bernini-R — this covers only the expert resident in memory). This
is a regularizer, not a speedup on its own: the forward pass still runs
every module (a frozen module's learned delta stays part of the model), so
freeze mode's savings are about training capacity, not wall time — rebuild
mode is the one that actually frees VRAM.

The ranking runs **per projection group**, not globally (`adaptive_heat.py`,
`select_active`): every block's `to_v` is ranked only against other `to_v`
projections, never against `ff.gate` or another shape entirely. A raw
weight-change norm is not comparable across matrix shapes — under
grouped-query attention a `to_v` delta has an order of magnitude fewer
elements than a feed-forward delta, so one global ranking would retire an
entire pathway (e.g. all attention value/output projections) on shape alone
rather than on whether it actually stopped learning. Each group also keeps
its own share of the floor below, so no pathway can be frozen out entirely.
A family whose module names carry no block index falls back to a single
global ranking across the whole model, and the run says so in its log.

Pick a **preset** (the same Conservative / Balanced / Aggressive factory
presets, or any of your own) to seed **Warm-up** (share of training left
untouched before measurement starts), **Energy kept** (share of a group's
weight-change norm that must remain active), **Floor** (`min_active_pct`,
the minimum fraction of each projection group that can never be frozen),
**Heat smoothing** (the EMA factor applied to each measurement — higher
reacts slower), the **measurement interval** in steps, and the **action**
(Freeze vs Rebuild — Rebuild adds a **minimum shrink to rebuild** threshold so
a marginal narrowing doesn't trigger a relaunch by itself). Editing any knob
after selecting a read-only factory preset branches it into your own template
copy automatically. Presets only seed values at selection time — the job
stores the knobs themselves, so editing a preset afterward never changes a
run that already queued. See the Templates guide's "Adaptive" domain for how
these presets live in the template system.

### Timestep sampling — Resolution-Aware Dynamic Curriculum (RADC)

**What.** `timestep_sampling` (in Training Dynamics) picks which noise levels
the run trains on and how their probability is shaped: `logit_normal`
(default), `uniform`, `sigmoid`, `cosmap`, `mode`, `flux_shift`, `model_shift`,
or `radc`. Every other mode does not change with training progress (some,
like `flux_shift`/`model_shift`, still vary per batch with sequence length,
but none track how far along the run is). `radc` — Resolution-Aware Dynamic
Curriculum — is the one mode that **moves with progress**: it shifts a
Gaussian sampling window across the noise range as the run advances
(`backend/app/engine/strategies/timestep_sampling.py`).

**Why.** Early in training, the model has nothing yet — there is no detail to
refine, only structure and composition to learn, which lives in the
high-noise steps. Late in training structure is settled and what is left to
improve is texture and fine detail, which lives in the low-noise steps. A
fixed distribution spends the same attention on both phases throughout;
RADC is designed to spend it where the run needs it at that point in
training instead. That the sampling window moves as described is verifiable
in the code and its tests; that this produces better structure or detail
than a fixed distribution is the hypothesis behind the feature. One
measurement supports it on held-out loss, for one model and one dataset (see
**Uniform share** below) — judge it on your own samples.

**How.** Four knobs, all in Training Dynamics once `timestep_sampling` is set
to `radc` (`backend/app/engine/models/base.py`):
- **Noise focus at training start** (`radc_start`, default `0.8`) — where the
  sampling window centers at step 0, on the model's own noise scale (`1.0` =
  pure noise/structure, `0.0` = clean/detail).
- **Noise focus at training end** (`radc_end`, default `0.2`) — where it
  centers by the final step; the run interpolates linearly between the two.
- **Curve width** (`radc_width`, default `0.5`) — how broad the sampling
  window is around that center (`0.1` = tightly focused, `1.0` = broad).
- **Resolution cross-influence** (`radc_res_influence`, default `0.15`) — for
  multi-resolution datasets, nudges the center further toward detail for
  high-resolution images late in the run and keeps low-resolution images on
  structure longer, since a small image has less detail to refine in the
  first place (`0` disables the effect). Measured in transformer tokens, not
  pixels: images above roughly 1024² all count as full resolution, so the
  spread only shows up in datasets that mix clearly smaller images in too.
  HiDream-O1 (pixel patches) and ACE-Step 1.5 (audio latents) have no grid for
  it, so the field is hidden for them.
- **Uniform share** (`radc_uniform_prob`, default `0.0`, off) — that share of
  the draws is taken uniformly over the whole noise scale instead of from the
  curve, so no noise level goes untrained however narrow the curve is.
  It is off by default because it was measured to change nothing overall:
  on FLUX.3 Klein (2000 steps, two training seeds, 6 held-out images, start
  `0.9`, end `0.3`, width `0.5`), a share of `0.1` moved the held-out loss by
  `+0.00002` against `0.0`, inside the `0.00047` noise floor. It lowered the
  loss slightly in the low-noise bands and gave that back at high noise. In
  the same runs, `radc` with the corrected focus trained to a lower held-out
  loss than `uniform` (by `0.00145`) and `logit_normal` (by `0.00257`), both
  above the noise floor in every band: one model and one dataset, so judge it
  on your own samples too.

**On the model's own noise scale.** The four numbers describe a noise fraction
on the model's own scale, `0` clean and `1` pure noise, in every family that
offers `radc`, and no family shifts, warps or reverses that draw afterwards.
Earlier versions did in some families, so the same numbers trained somewhere
else. A saved config is not rewritten, and a job resumed across the update
continues on the corrected focus. Measured with start `0.9`, end `0.3` and
width `0.2` (the median noise fraction at the first and the last step; the set
focus gives `0.88` and `0.30`), the earlier versions trained at:
- **FLUX.3:** about `0.98` → `0.75`, under its fixed 6.93 shift, and the
  resolution term did nothing. For the earlier behaviour, set the start and the
  end near those values.
- **Bernini-R:** about `0.97` → `0.88` on 14B and `0.97` → `0.68` on 1.3B,
  under its `timestep_shift` warp.
- **MiniMax-H3:** about `0.99` → `0.84`, under its video sigma shift.
- **Boogu-Image** (base, edit, turbo) **and Ideogram 4:** backwards, about
  `0.12` → `0.70`: their clock counts the clean fraction. Every mode now turns
  the drawn noise fraction into their clock. The symmetric modes (`uniform`,
  `sigmoid`, `logit_normal` with mu `0`) draw the same distribution as before;
  `flux_shift`, `cosmap`, `mode`, `model_shift` and `logit_normal` with another
  mu now lean to the side their help names.
- **FLUX.2:** on focus, but the loss was weighted by the same curve, which
  counted it twice (the effective curve was about 0.7 of the set width). FLUX.2
  no longer weights the loss, so its runs spread wider than before.

**What to expect.** The sampling center moves smoothly from `radc_start`
toward `radc_end` over the whole run — there is no discrete phase switch to
watch for, no log line that says "curriculum stage 2 begins now". If a
multi-resolution dataset is attached, higher-resolution images will
increasingly draw their training timesteps from the low-noise end as the run
progresses; this is a training-time internal, not something the sample
previews will visibly show you step to step.

**On WAN 2.2,** `radc` also decides how often each expert trains: a dual-expert
run picks the high-noise expert as often as the curve puts mass above the
expert boundary. With the defaults, on a video-sized latent and boundary
`0.875`, that is about 22% of steps at the start, 3% halfway and under 0.1% at
the last step, so the high expert trains rarely late in a run.

**On WAN 2.2 and Bernini-R, in every mode,** each expert's timesteps stay in its
range by redrawing from the configured distribution, so within its range an
expert sees that distribution's own shape. A draw used to give up after 64 tries
and land on the boundary. On WAN 2.2 that was about 19% of the high expert's
draws with the default `logit_normal` and most of them late in a `radc` run, all
on timestep 875. Bernini-R, whose shift gives the high range more mass, had about
1% there late in a `radc` run and none with its default `mode`. Those draws now
spread over the range, so such a job trains differently from its next step, a
resumed one too. A draw that lands in range at once uses the same random numbers as
before; one that needs redraws uses more, so later draws of a seed differ from
those of an earlier version. How often each expert trains doesn't change.

Only a range with next to no mass still ends on the boundary, such as
`radc_width` `0.1` late in a run: a draw stops after 1,000,000 candidates, which
a batch of 4 fills on average down to a range of 1 in 250,000. Each such draw
costs tens of milliseconds of CPU and logs a warning
(`expert_timestep_rejection_exhausted` on WAN 2.2,
`bernini_r_band_redraw_exhausted` on Bernini-R), and a job then mostly sees that
one timestep; a higher `radc_end` or `radc_width` keeps it spread.

On FLUX.2, the curve decides which timesteps get drawn and nothing else: FLUX.2
no longer weights the loss by it. Each batch still draws from its own centre,
resolution cross-influence included: with the defaults, at the last step, a batch
of 4096 tokens or more draws around `0.05`, and one of 256 tokens or fewer around
`0.35`. The loss of such a run reads differently from an earlier version's for
that reason alone.

### Opt-in noise samplers

**What.** `noise_sampler` (in Training Dynamics) is off by default, and off
changes nothing: the run draws with `timestep_sampling` exactly as before, the
same timesteps from the same random numbers, with no sampler state saved and
the checkpoint's training state byte for byte what it was. Set it to `two_phase` or `band_table` and that sampler replaces
`timestep_sampling` for the run (the log says so once, at the start). Either
one draws a noise fraction, `0` clean and `1` pure noise, the same coordinate
the validation bands use, and the run turns it into the model's own timestep
on a clock measured from the model's own noising. So the same numbers train
the same noise levels on every model, SDXL included.

**`two_phase`.** Starts middle-heavy and ends flat. For the first
`two_phase_warm_fraction` of the run (default `0.3`) it draws from a
logit-normal centred on the middle of the noise range, its width set by
`two_phase_middle_width` (default `1.0`; at `1.0` about 73% of draws land
between `0.25` and `0.75`). Over the next `two_phase_transition_fraction`
(default `0.3`) it mixes in a uniform draw step by step, up to the share
`two_phase_end_uniform` (default `1.0`, fully uniform), and keeps that mix to
the end. The two fractions together can't exceed 1.

**`band_table`.** Draws each validation band (`validation_timestep_bands`,
clean to noisy) with the probability its table gives, uniformly inside the
band. `band_table` takes one number per band; they must sum to 1 and none may
be below `band_table_floor` (default `0.01`), so no band stops training.
Leave it empty for a uniform table.

**The two objectives.** `band_table_objective` says what the table means:
- `reweighted` (default): the table changes what training optimizes. A band
  drawn twice as often weighs twice as much in the loss.
- `fixed_target`: the configured table is the objective, and each draw carries
  an importance weight (the table's probability over the probability it was
  drawn with), so a different drawing policy changes only where the samples
  land, not what the run optimizes. The weight is neither clipped nor
  normalised, so a rarely drawn band gives large weights; on the noise range a
  model really draws in (a clock that never reaches pure noise, one expert's
  range) the weight is taken over that range.

Every step's log line names the sampler and the objective, and the LoRA's
metadata carries both (`ss_noise_sampler`, `ss_noise_sampler_objective`), so a
file says how it was trained. A checkpoint keeps the sampler's random stream
and its table, so a resumed run draws what the unbroken run would have. A
resume under other sampler settings logs a warning and starts the sampler
afresh.

**On WAN 2.2 A14B and Bernini-R,** the high-noise expert trains as often as
the sampler's density puts mass above the expert boundary, worked out exactly
from the density, and each expert draws only in its own range.

**What it refuses.** At the start, `fixed_target` on HiDream-O1, LTX-2 and
MiniMax-H3: those families compute their own step loss and don't apply the
weight (`reweighted` works on them). A table of the wrong length, below the
floor, or not summing to 1 is refused before training. At the first step, a
table with next to no mass in the noise range the model can reach, or in one
trained expert's range, is refused, naming that range.

**Measuring it.** `backend\scripts\noise_coordinate_map.py` shows, per model
and phase, how the draws of `--sampler two_phase` or `--sampler band_table`
spread over the validation bands; `compare_samplers.py` takes the
`noise_sampler` keys as arm settings (on SDXL as well, which takes no
`timestep_sampling` arm). No default changed: both samplers are new options
to measure, not a recommendation.

**The RADC controller.** `radc_controller_enabled` (in Advanced Engine, off by
default for every model) lets the held-out validation passes move the
`band_table` while the run trains. It needs validation on, `noise_sampler:
band_table` and 2 or more `validation_noise_draws`; turned on without
validation or without the band table, the run refuses to start and names the
missing setting. After each validation pass the controller reads the last
three passes: a band whose held-out loss falls steadily, by more than the noise
draws disagree, gets a little more of the draws. With fewer passes, too few
images, one draw, an unsteady trend or a gap in the passes it holds and says
why. Every change is bounded: each band keeps at least its floor (the larger of
8% shared over the bands and `band_table_floor`), one change moves at most 10%
of the table, and no band rises more than twice its neighbour against the
starting table. A changed table is a trial: it is kept once validation is
known to be better than before it (at the earliest after 2 passes), reverted at
once when validation is known to be worse, and reverted after 4 passes that
prove neither. A new table takes effect between optimizer steps, never inside
one: the pass after step `s` decides before step `s + 1` begins, so step
`s + 1` is the first to draw a trial's table, or the table a revert brings
back. When the training loss
falls while validation gets worse two passes in a row, the job log advises
stopping; nothing stops the run. Each decision is a line in
`radc_controller.jsonl` in the job's output folder, with its reasons and
evidence, and one `RADC controller:` line in the job log. A checkpoint keeps
the controller, so a resumed run continues its version count and its accepted
tables; a resume whose saved controller and saved sampler disagree on the
table stops and names both versions. A resumed run's log keeps only the
decisions of the branch it continues, as the validation history does (see
**One history per training** below); its `resume` line follows them.

### Held-out validation

To compare training settings, turn on `validation_enabled` under **Advanced
Engine**. A share of your images then stays out of training, and at regular
steps the run measures its loss on them, on images the LoRA never saw. It's off
by default, and with it off a run trains on every image exactly as before.

Use it for experiments. The held-out images don't train, so once you've found
the settings you like, retrain them on all your images: that's the LoRA to keep.

**How the split works.** The split is by source image: all repeats, buckets and
captions of a file stay together, and near-identical images stay on the same
side, so a held-out photo can't have a near-copy in training. The split depends
only on your files and `validation_split_seed`, so runs you compare see the same
held-out images, whatever their training seed. To keep every image in training,
name a separate dataset in `validation_dataset` instead.

If a run's output folder records a different split, for example after you changed
the split seed, the dataset, the trigger word, a caption prefix, a held-out
image's caption or the number of noise bands, the job stops rather than mix
numbers that can't be compared. Restore them, or train under another LoRA name.
The number of noise draws and the validation interval may change on a resume.

**Reading the numbers.** Each pass measures every held-out image at the centre
of each noise band, with the same noise every time and without the run's loss
weighting, so numbers from different steps and different runs can be compared.
It measures the weights a sample would use: the EMA weights with EMA on, and a
schedule-free optimizer's evaluation weights. Each image keeps the caption it had
when the job started.
The output folder gets two files:

- `validation_split.json`: which images were held out, and the settings that
  chose them.
- `validation_metrics.jsonl`: one line per pass, with the loss per band, their
  mean, the worst band and the seconds the pass took. Each line also keeps every
  held-out image's own losses per noise draw and band (`image_band_loss`), the
  image keys, the number of draws and the training seed the run applied.

Compare runs band by band, since a change can help at one noise level and hurt
at another. A loss that rises while the training loss keeps falling points to
overfitting. A few images show clear differences, not small ones.

**What it costs.** A pass is `images × bands × draws` forward passes: 8 images,
8 bands and one draw are 64 per pass. Each runs at step 0, every
`validation_every_n_steps` and at the last step.

**Noise draws.** With `validation_noise_draws` above 1, each image is measured
under that many fixed noise draws instead of one. Draw 0 is the same noise as
with one draw, and every draw is the same in every pass and every run, so the
draws measure how much the measurement itself varies. They cost time: 4 draws
make a pass four times as long. Latents and captions are encoded once per image.

**Comparing runs.** To ask whether one setting beats another, run each setting
with two or more training seeds (`seed`) into separate output folders, then
compare the folders:

```
backend\venv\Scripts\python.exe backend\scripts\compare_validation_runs.py --run uniform=outputs\a_seed42 --run uniform=outputs\a_seed43 --run radc=outputs\b_seed42 --run radc=outputs\b_seed43
```

Each `--run` is `<setting name>=<output folder>`. The comparison takes the last
step every run has (or `--step`), and for each pair of settings, overall and per
noise band, prints:

- the **gap**: the mean over the held-out images of the difference in loss;
- its **95% interval**, from resampling the held-out images (`--resamples`,
  seeded by `--seed`, so the same command prints the same numbers). It needs at
  least 5 held-out images;
- the **noise floor**: the largest gap between two seeds of the same setting.
  It is a minimum bar from the seeds you ran, not a significance test;
- with two or more noise draws, the **measurement noise**: how much the gap
  varies from draw to draw, flagged when it is as large as the gap.

A pair **beats the noise floor** when its interval excludes zero and its gap is
larger than the floor; otherwise it is **within the noise floor**. Without an
interval or a floor (too few images, one seed per setting, or runs recorded
before per-image losses were kept) it gets **no verdict**, with the reason.
`--json <file>` also writes the report as JSON.

The comparison refuses runs that don't measure the same thing: other held-out
images, other noise bands, other models (each split file names the model its run
trains; an older one that doesn't gets a note in the report), one folder given
twice, two runs of one setting with the same seed, or a history whose steps
repeat or go back, or with a record written on another branch than its last
record. A loss a pass couldn't compute (written as null) makes only that step
unusable: compare at another `--step`.

**One history per training.** A resume continues in the same output folder. Each
start of a job, fresh or resumed, first trims `validation_metrics.jsonl` and
`radc_controller.jsonl` to the branch it continues: the lines written on the way
to the weights it starts from, one per step, all before its first step. A start
without a checkpoint keeps none of an earlier history. The other lines are set
aside, byte for byte, in `<name>.superseded-<date>-<time>Z.jsonl` (UTC) beside the file,
and the job log says how many and where; nothing measured is deleted. Every new
line names the start that wrote it (`segment`), and every validation record also
the starts that led to its weights (`lineage`), which a checkpoint keeps too.
Lines written before records named their start can't be traced: they stay by
their step, and the job log warns how many. A trim that fails leaves the file as
it was, and the job log says why; the run goes on. A line once set aside isn't
brought back: resuming an older checkpoint after a newer branch ran leaves a gap
in the history where that older branch's later steps were, never another
branch's numbers.

**Comparing timestep samplers in one command.** `backend\scripts\compare_samplers.py`
trains and compares the runs for you. Copy `backend\scripts\compare_samplers.example.json`,
set `reference_job` to the id of a finished job, and name the arms (each a set of
timestep keys; `{}` is the model's own default draw), two or more `seeds`, the
validation cadence, a `port` of its own and the `limits` that stop a run:

```
backend\venv\Scripts\python.exe backend\scripts\compare_samplers.py my-comparison.json --dry-run
backend\venv\Scripts\python.exe backend\scripts\compare_samplers.py my-comparison.json
```

Every run trains the reference job's settings with only the sampler and the seed
changed (seed by seed, the arms in config order), so an arm never inherits the
reference job's own sampler. It runs beside your backend without touching it: each
run gets a backend of its own on the configured port, and works on copies of the
dataset (without its caches), database and settings in the work folder
(`backend\outputs\sampler_compare\<name>` unless `work_dir` says otherwise). Model
weights are only read: a missing one fails the run unless `allow_downloads` is
true. A run stops, with both of its processes ended, when the card runs hotter,
fuller or longer than the limits, the host runs short of RAM, the log stalls, or
the run used another sampler or split than asked for; `logs\<run>.telemetry.csv`
holds a row every few seconds. On a host with two or more cards, set
`CUDA_VISIBLE_DEVICES` to the one card to train on and `CUDA_DEVICE_ORDER=PCI_BUS_ID`
before you start, or no run starts: the card watched must be the one the trainer
uses. `report.txt` then gives the noise floor and every
pair's verdict, and a row per run. `--dry-run` checks the config, the reference
job, the port and the card and starts nothing; `--report-only` writes the report
over the runs that finished. A finished run is reused only while everything that
sets its result is unchanged: change the reference job, the steps, the validation
or an arm, and the next start trains nothing and names each run with the key that
differs.

**The same test for every family.** `backend\scripts\compare_sampler_families.py`
runs that comparison for each family you list, one family after the other. Copy
`backend\scripts\compare_sampler_families.example.json` and give `families` a
list of `{"family": ..., "reference_job": ...}` entries (the family's id as the
model's definition names it, and a finished job of that family, or `null` while
you have none); the arms, the `baseline` arm (the family default, required), the
seeds, steps, validation, port and limits are shared. Each family gets one
verdict: `candidate` when an arm beats the family default by more than the noise
floor, `default kept`, `no verdict` with its reason (a run that stopped, a refused
run, a reference job of another family), or `unsupported` when it has no reference
job. A family that stops does not stop the others, unless a process of its runs
outlives its kill: then the families after it start nothing and get `no verdict`
with that reason. `family_matrix.txt` in the work folder
(`backend\outputs\sampler_compare_matrix\<name>`) lists the candidates, every
negative result (`default kept`) with each arm's reason and gap, every `no verdict`
with its reason and the arm lines its report holds, and the unsupported families;
`family_matrix.json` holds the same rows. Started again, the matrix trains only the
runs not yet finished. Each family's own folder, `families\<family>`, is an
ordinary comparison folder: a comparison file with the same settings, the name
`<name>-<family>`, `family` set and that folder as its `work_dir` works on it with
`compare_samplers.py` too.
`--dry-run` runs every family's own checks and starts nothing.

**What it doesn't take.** Validation works on standard image datasets. Video,
audio and paired-edit datasets, adaptive targeting's rebuild action, and the
SDXL, HiDream-O1, WAN 2.2 and Bernini-R families stop the job at the start, with
the reason.

## Read the estimate before you start

The **Estimate** card at the top of the right rail (the same one Quick Train
uses) shows wall time, throughput, VRAM, output size and disk footprint, each
with a confidence sub-label — `calibrated · N runs` once the backend has
history for this model, `estimated · defaults` before that. If no local runs
exist yet, an **Update stats from history** button backfills calibration from
past jobs and re-estimates. Treat every figure here as a planning estimate,
not an admission guarantee — it's least reliable for a definition with no
calibration history yet, and Windows shared-memory spillover behaves
differently from what a static estimate can capture. Below it, the **VRAM report** card breaks the
estimate down by component (model weights, text encoder, activations,
optimizer state, headroom, …) as a proportional bar plus a legend, with any
backend warnings about the configuration listed underneath, and — once a
learning-rate schedule is known — a one-line LR schedule readout.

## Start the run

**Start Training Session**, in the sticky bar at the bottom of the form, is
disabled until every section is valid. Queuing a job hands the whole
configuration to the [Jobs screen](jobs-guide.md), where you watch it run,
pause, resume or soft-stop it, and download the finished LoRA once it
completes.

**Resuming a run.** A checkpoint also saves the random streams (torch, CUDA,
Python and NumPy), and a resume continues them, so a seeded job doesn't replay
the noise and timesteps of its first steps. A resume still isn't identical to
an uninterrupted run: the position in the batches isn't saved, so a resumed run
starts a new shuffled epoch. A `seed` changed at resume wins: the streams start
from the new seed and the saved ones are ignored, logged as
`rng_state_seed_changed_on_resume`. On fewer GPUs than the checkpoint saw, the
streams of those present are restored. A checkpoint from before this has no
saved streams: it resumes as it always did, from the seed, logged once as
`rng_state_missing_on_resume`.

In `swap` mode (`expert_swap_mode`), only a dual-expert job's model weights leave
the GPU. Both experts' optimizer state stays on it, in a resumed run as in an
uninterrupted one, and takes VRAM beside the active expert (with AdamW, two
tensors the size of each expert's LoRA).

### What a job records about the card

Every job on an NVIDIA card writes the card's state to its `job_log.jsonl`, in
the run's output folder, about every 10 seconds. It runs beside the training
loop, so a stalled loop still leaves a record, and it only reads: it changes
nothing about the training. Each `gpu_health` line holds the temperature, the
margin to the card's limit, the fan, the clocks, the power draw and limit, and
the throttle reasons and counters. A card that can't be read writes one line
when it goes and one when it comes back, not one every 10 seconds. These lines
stay out of the log you see on the Jobs screen. They add about 1.5 MB to the
file over a 12-hour job.

Each line names its card by the PCI bus id. With one card, that is the card.
With several, the record is of the card the job trains on: it is known from the
start when `CUDA_VISIBLE_DEVICES` names the card by its UUID or
`CUDA_DEVICE_ORDER=PCI_BUS_ID` is set, and otherwise once training begins, as
CUDA's own order of the cards can't be read from outside. Until then nothing is
recorded, rather than a reading of another card.

When the job ends, one line of that visible log sums it up:

```text
gpu_health_summary: recorded for 2 h 14 min; peak temperature 78 C, lowest margin 12 C to the card's limit, peak fan 62%; thermal throttling grew by 3 ms, power throttling grew by 3.2 min. The last good reading: 71 C, margin 19 C, fan 55%, 412.5 W of 600 W, throttle reasons sw_power_cap.
```

- **Lowest margin** is how close the card came to its limit. Near 0 C, heat is
  what limits it.
- **Thermal throttling** and **power throttling** are how much time the card
  spent slowed down for that reason during this job. Power throttling is routine
  with a power limit set; thermal throttling is the one to look at.
- **Not known** means this card doesn't report that value.
- **The card was unreadable** says when it stopped answering, for how long and
  with what error, and the last good reading above it is what the card looked
  like before that.
- **Which of the cards this job trains on was not known** means a job on a
  machine with several cards ended before training began, so nothing was
  recorded.
- **Had not returned** means a read of the card, or a write to the log, was still
  hanging when the job ended. The job ended all the same.

A force stop from the Jobs screen kills the process at once, so that run has no
summary: its `gpu_health` lines up to that moment are the record. On a stuck disk
the job gives up on its log and exits, which can leave it without the summary
and the last line, and the Jobs screen then reports it as stopped unexpectedly.

## Recipes

**First run for a new model on a project.** Model Selection → pick the
family and definition → General Settings → attach the project's
dataset → check the VRAM estimate → Start. Once it's tuned the way you like,
Template Selection → **Clone as New Template** so the next dataset for this
client and model starts from it instead of a blank form.

**Reuse a client's setup.** Template Selection → pick their template for this
model → General Settings → swap in the new dataset → Start. Nothing
else needs re-deciding — that's the same "a new dataset arrives" arc the
Projects guide ends on.

**Recover VRAM headroom on a long run.** Turn on Adaptive Layer Targeting,
set the action to **Rebuild**, and give it a **minimum shrink to rebuild**
that only triggers on a real narrowing — the reclaimed optimizer-state VRAM
can go toward a larger batch size or resolution on the next attempt.

## What survives an update

A queued or running job's configuration is a snapshot taken at Start —
editing the template afterward, or upgrading the app, never changes a job
already in the queue or in history. Training templates themselves live in
the same database as everything else and are untouched by an update.

## Field reference (generated from the schema)

<!-- This heading is a machine anchor, not prose: `backend/scripts/
     docs_schema_explainers.py` looks for it verbatim (`_SECTION_HEADING`) to
     find the generated blocks below. Renaming it makes --check report all
     nine groups as stale. Change the tool's constant in the same commit or
     leave the wording alone. -->


<!-- schema-explainers:INTRO start -->
Generated from the training schema and the in-app help texts, and regenerated whenever either changes. Where a field has a `?` icon in the form, the text below is that icon's tip, verbatim. Fields without one (currently 25, mostly Video Settings) are marked "From the schema:" and show the schema's own description instead, which the form does not display anywhere. Headings below are the form's own group names; fields within a group are alphabetical, not the form's own field order.
<!-- schema-explainers:INTRO end -->

This is a reference to the *base* schema every family shares — not a full
picture of what the screen shows. It collapses `datasets` and `sample_prompts`
to a one-line array entry each, even though every row is itself a small
object (see General Settings and Sampling above for what the nested fields
actually are). It also can't show the bespoke, hand-built controls that
aren't ordinary schema fields at all: **Model Selection**, **Template
Selection**, the **target layers** picker inside LoRA Parameters, **block
swapping** inside VRAM Budget, and the **Adaptive Layer Targeting** card —
each documented in its own section above. The selected definition and
template remain authoritative in the running form: a definition's YAML can
override a default shown here or hide a field entirely through its declared
capabilities, so what you see on screen for a given model always wins over
this list.

### General Settings

<!-- schema-explainers:BASE start -->
- **Cache Latents** (`cache_latents`) — Pre-encode images through the VAE and cache to disk for speed. Placeholder: {cache_latents} *(schema: Cache latents to disk for speed)*. Default `True`.
- **Datasets** (`datasets`) — From the schema: List of datasets to train on. Default required, no default.
- **Global Triggerword** (`global_triggerword`) — A unique keyword prepended to every caption during training. Placeholder: {global_triggerword} *(schema: Global triggerword (e.g. 'CarConcepts'))*. Default `""` (empty).
- **H Flip** (`h_flip`) — Randomly flip images horizontally during training (50% chance per sample). Placeholder: {h_flip} *(schema: Random horizontal flip augmentation (50% chance per sample))*. Default `False`.
- **Lora Name** (`lora_name`) — Identifier used in filenames and checkpoint directories. Supports {placeholder} syntax. *(schema: LoRA filename — supports {placeholder} syntax for dynamic naming)*. Default `my_lora`.
- **Lora Prefix** (`lora_prefix`) — Prefix for LoRA filename. Placeholder: {lora_prefix} *(schema: Prefix for LoRA filename (auto-derived from dataset name))*. Default `""` (empty).
- **Lora Suffix** (`lora_suffix`) — Suffix for LoRA filename. Placeholder: {lora_suffix} *(schema: Suffix for LoRA filename (auto-derived from dataset name))*. Default `""` (empty).
- **Mixed Precision** (`mixed_precision`) — Precision used during training forward/backward passes. Placeholder: {mixed_precision} *(schema: Training precision)*. Default `fp16` (choices: `no`, `fp16`, `bf16`).
- **Output Dir** (`output_dir`) — Directory where checkpoints and final LoRA files are saved. Placeholder: {output_dir} *(schema: Where to save results)*. Default `./outputs`.
- **Save Precision** (`save_precision`) — Precision of the final saved LoRA weights. Placeholder: {save_precision} *(schema: Precision of the saved LoRA (FP32 = 2x Size))*. Default `fp16` (choices: `fp16`, `bf16`, `fp32`).
- **V Flip** (`v_flip`) — Randomly flip images vertically during training (50% chance per sample). Placeholder: {v_flip} *(schema: Random vertical flip augmentation (50% chance per sample))*. Default `False`.
<!-- schema-explainers:BASE end -->

### Training Dynamics

<!-- schema-explainers:STRATEGY start -->
- **Band Table** (`band_table`) — From the schema: Probability of each validation band, clean to noisy, one per band (empty = uniform); it must sum to 1 and keep every band at or above the floor. Default `None`.
- **Band Table Floor** (`band_table_floor`) — From the schema: Smallest probability any band may have, so no band starves. Default `0.01` (range 0.001 to 0.5, step 0.005).
- **Band Table Objective** (`band_table_objective`) — From the schema: reweighted: the table changes what training optimizes; fixed_target: an importance weight keeps the objective of the table on the run's range under any policy. Default `reweighted` (choices: `reweighted`, `fixed_target`).
- **Bucketing Mode** (`bucketing_mode`) — How images are assigned to resolution buckets. Placeholder: {bucketing_mode} *(schema: Kohya: single best resolution per image. Multi: image appears at every qualifying resolution (more latent diversity).)*. Default `kohya` (choices: `kohya`, `multi`).
- **Control Resolution** (`control_resolution`) — From the schema: Base resolution for control images in paired edit training (0 = follow the target's bucket). Qwen-Edit recommends 1024. Default `0` (range 0 to 2048, step 64).
- **Guidance target** (`distillation_guidance_scale`) — From the schema: Contrastive guidance: the target is u + s*(v - u), u the blank-prompt prediction; 1 trains as without guidance (empty = the model's default). Default `None` (range 1.0 to 10.0, step 0.1).
- **Guidance schedule** (`distillation_guidance_schedule`) — From the schema: constant: s at every noise level; sigma: 1 + (s - 1) * sigma, weaker toward clean (empty = constant). Default `None`.
- **Distillation handling** (`distillation_handling`) — From the schema: How training compensates for a distilled model: a frozen training adapter, contrastive guidance, both, or none (empty = the model's default). Default `None`.
- **Fixed Sigmas** (`fixed_sigmas`) — From the schema: The sigmas fixed_sigmas draws from, uniformly (each in (0, 1]; a model distilled to a fixed schedule trains on its levels). Default `None`.
- **Flux Shift Base** (`flux_shift_base`) — Shift factor applied to low-resolution images. Placeholder: {flux_shift_base} *(schema: Base shift for low-res images)*. Default `0.5` (range 0.0 to 2.0, step 0.1).
- **Flux Shift Max** (`flux_shift_max`) — Shift factor applied to high-resolution images. Placeholder: {flux_shift_max} *(schema: Max shift for high-res images)*. Default `1.16` (range 0.5 to 3.0, step 0.1).
- **Gradient Accumulation Steps** (`gradient_accumulation_steps`) — Accumulate gradients over N steps before updating weights. Placeholder: {gradient_accumulation_steps} *(schema: Steps before optimizer update)*. Default `1` (range 1 to 128, step 1).
- **Gradient Checkpointing** (`gradient_checkpointing`) — Trade compute for VRAM by recomputing activations during backward pass. Placeholder: {gradient_checkpointing} *(schema: Trade speed for VRAM savings by recomputing activations (disable on 96GB+ for faster training))*. Default `True`.
- **Keep Last Checkpoints** (`keep_last_checkpoints`) — From the schema: Keep only the last N checkpoints (0 = keep all). Default `0` (range 0 to 99, step 1).
- **Logit Normal Mu** (`logit_normal_mu`) — Mean of the logit-normal distribution (0.0 = centered). Placeholder: {logit_normal_mu}. Default `0.0` (range -2.0 to 2.0, step 0.1).
- **Logit Normal Sigma** (`logit_normal_sigma`) — Width of the logit-normal distribution (1.0 = standard spread). Placeholder: {logit_normal_sigma} *(schema: Std of the logit-normal distribution)*. Default `1.0` (range 0.1 to 3.0, step 0.1).
- **Max Train Steps** (`max_train_steps`) — Total number of optimizer steps before training ends. Placeholder: {max_train_steps} *(schema: Maximum number of steps)*. Default `1000` (min 1, step 100).
- **Mode Scale** (`mode_scale`) — Higher values increase emphasis on mid-range timesteps. Placeholder: {mode_scale} *(schema: Scale for mode sampling (>1 = more mid-range emphasis))*. Default `1.5` (range 1.0 to 5.0, step 0.1).
- **Model Shift Std** (`model_shift_std`) — From the schema: Std of the logit-normal draw for model_shift timestep sampling. Default `1.0` (range 0.1 to 3.0, step 0.1).
- **Noise Sampler** (`noise_sampler`) — From the schema: Opt-in training noise sampler: off keeps timestep_sampling; two_phase starts middle-biased and turns uniform; band_table draws each validation band with the table's probability. Default `off` (choices: `off`, `two_phase`, `band_table`).
- **Persist Embeddings** (`persist_embeddings`) — Include the text embedding cache manifest in checkpoints for seamless resume. Placeholder: {persist_embeddings} *(schema: Store embedding cache manifest in checkpoints for resume)*. Default `True`.
- **Persist Latents** (`persist_latents`) — Include the latent cache manifest in checkpoints for seamless resume. Placeholder: {persist_latents} *(schema: Store latent cache manifest in checkpoints for resume)*. Default `True`.
- **Radc End** (`radc_end`) — Where the noise emphasis ends at the final training step, on the model's noise scale (0 = clean). Placeholder: {radc_end} *(schema: Noise focus at training end, on the model's own noise scale (low = detail refinement))*. Default `0.2` (range 0.0 to 1.0, step 0.05).
- **Radc Res Influence** (`radc_res_influence`) — How much image resolution affects the noise focus at each training stage. Placeholder: {radc_res_influence} *(schema: Resolution cross-influence (0=off))*. Default `0.15` (range 0.0 to 0.5, step 0.05).
- **Radc Start** (`radc_start`) — Where the noise emphasis begins at the start of training, on the model's noise scale (1 = pure noise). Placeholder: {radc_start} *(schema: Noise focus at training start, on the model's own noise scale (1.0=pure noise, 0.0=clean))*. Default `0.8` (range 0.0 to 1.0, step 0.05).
- **Radc Uniform Prob** (`radc_uniform_prob`) — Share of radc draws taken uniformly over all noise levels (0 = off). Placeholder: {radc_uniform_prob} *(schema: Share of radc draws taken uniformly over the model's noise scale (0=off))*. Default `0.0` (range 0.0 to 1.0, step 0.05).
- **Radc Width** (`radc_width`) — How broad or narrow the Gaussian sampling curve is. Placeholder: {radc_width} *(schema: Curve width (0.1=focused, 1.0=broad))*. Default `0.5` (range 0.05 to 1.0, step 0.05).
- **Resolutions** (`resolutions`) — Target pixel resolutions for aspect-ratio bucketing. Placeholder: {resolutions} *(schema: Target resolutions for bucketing)*. Default `[1024]`.
- **Resume From Checkpoint** (`resume_from_checkpoint`) — Path to a checkpoint directory to continue training from. Placeholder: {resume_from_checkpoint} *(schema: Path to a checkpoint directory to resume from)*. Default `""` (empty).
- **Save Every N Steps** (`save_every_n_steps`) — Save a full checkpoint every N optimizer steps (0 to disable). Placeholder: {save_every_n_steps} *(schema: Save a checkpoint every N steps (0 to disable))*. Default `0` (min 0, step 50).
- **Timestep Sampling** (`timestep_sampling`) — Distribution used to sample noise timesteps during training. Placeholder: {timestep_sampling} *(schema: Timestep sampling strategy for training (HiDream-O1 runs flux_shift/model_shift as uniform and ignores radc_res_influence; SDXL hides it))*. Default `logit_normal` (choices: `logit_normal`, `uniform`, `sigmoid`, `cosmap`, `mode`, `flux_shift`, `radc`, `model_shift`, `fixed_sigmas`).
- **Timestep Uniform Prob** (`timestep_uniform_prob`) — From the schema: Fraction of timesteps drawn uniformly (mixed into shifted modes). Default `0.1` (range 0.0 to 1.0, step 0.05).
- **Train Batch Size** (`train_batch_size`) — Number of images processed per GPU in each forward pass. Placeholder: {train_batch_size} *(schema: Batch size)*. Default `1` (range 1 to 32, step 1).
- **Two Phase End Uniform** (`two_phase_end_uniform`) — From the schema: Uniform share of the draw after the transition (1 = fully uniform). Default `1.0` (range 0.0 to 1.0, step 0.05).
- **Two Phase Middle Width** (`two_phase_middle_width`) — From the schema: Width of the middle-biased (logit-normal) phase; smaller is more focused. Default `1.0` (range 0.1 to 3.0, step 0.1).
- **Two Phase Transition Fraction** (`two_phase_transition_fraction`) — From the schema: Share of the run across which the draw moves from middle-biased to its end mix. Default `0.3` (range 0.0 to 1.0, step 0.05).
- **Two Phase Warm Fraction** (`two_phase_warm_fraction`) — From the schema: Share of the run drawn middle-biased before the transition starts. Default `0.3` (range 0.0 to 1.0, step 0.05).
- **Use Cached Embeddings** (`use_cached_embeddings`) — Re-use text embedding cache from the checkpoint instead of re-encoding all captions. Placeholder: {use_cached_embeddings} *(schema: Re-use embedding cache from prior run (only encode new captions))*. Default `False`.
- **Use Cached Latents** (`use_cached_latents`) — Re-use latent cache from the checkpoint instead of re-encoding all images. Placeholder: {use_cached_latents} *(schema: Re-use latent cache from prior run (only encode new/changed images))*. Default `False`.
<!-- schema-explainers:STRATEGY end -->

### LoRA Parameters

<!-- schema-explainers:NETWORK start -->
- **Network Alpha** (`network_alpha`) — Scaling factor that controls LoRA weight influence during training. Placeholder: {network_alpha} *(schema: Alpha scaling factor)*. Default `8.0` (range 0.1 to 256, step 0.5).
- **Network Rank** (`network_rank`) — Dimensionality of the LoRA adapter matrices (higher = more parameters). Placeholder: {network_rank} *(schema: Dimension of the LoRA network)*. Default `16` (range 1 to 256, step 1).
- **Train Text Encoder** (`train_text_encoder`) — Also apply LoRA to the text encoder for better prompt understanding. Placeholder: {train_text_encoder} *(schema: Train text encoder along with UNet)*. Default `False`.
<!-- schema-explainers:NETWORK end -->

### Optimizer Settings

<!-- schema-explainers:OPTIMIZER start -->
- **Beta1** (`beta1`) — First moment (momentum) coefficient for Adam optimizer. Placeholder: {beta1} *(schema: Adam beta1 (momentum))*. Default `0.9` (range 0.0 to 1.0, step 0.01).
- **Beta2** (`beta2`) — Second moment (variance smoothing) coefficient for Adam. Placeholder: {beta2} *(schema: Adam beta2 (variance smoothing))*. Default `0.999` (range 0.0 to 1.0, step 0.001).
- **D Coef** (`d_coef`) — Prodigy's adaptive learning rate scaling coefficient. Placeholder: {d_coef} *(schema: Prodigy adaptive LR coefficient)*. Default `0.8` (range 0.1 to 2.0, step 0.1).
- **Decouple** (`decouple`) — Use AdamW-style decoupled weight decay in Prodigy. Placeholder: {decouple} *(schema: Decoupled weight decay (AdamW-style))*. Default `True`.
- **Growth Rate** (`growth_rate`) — Maximum allowed growth of Prodigy's learning rate per step. Placeholder: {growth_rate} *(schema: Max growth factor for d-estimate per step (1.02 = safe warmup))*. Default `1.02` (range 1.0 to 2.0, step 0.01).
- **Learning Rate** (`learning_rate`) — Controls how much weights change per optimization step. Placeholder: {learning_rate} *(schema: Learning rate (Prodigy/PPSF recommend 1.0))*. Default `0.0001` (range 0 to 10, step 1e-05).
- **Lr Scale Mode** (`lr_scale_mode`) — Automatically scales LR by effective batch size to maintain consistent training dynamics. Placeholder: {lr_scale_mode} *(schema: Scale LR by effective batch size (batch×accum). 'batch'=linear, 'sqrt'=conservative)*. Default `none` (choices: `none`, `batch`, `sqrt`).
- **Lr Scheduler** (`lr_scheduler`) — How the learning rate changes over the course of training. Placeholder: {lr_scheduler} *(schema: Learning rate scheduler)*. Default `constant` (choices: `constant`, `cosine`, `linear`).
- **Lr Warmup Steps** (`lr_warmup_steps`) — Gradually increase LR from 0 to target over N steps. Placeholder: {lr_warmup_steps} *(schema: Warmup steps for scheduler)*. Default `0` (min 0, step 10).
- **Optimizer Type** (`optimizer_type`) — Algorithm used to update model weights during training. Placeholder: {optimizer_type} *(schema: Optimizer algorithm for weight updates)*. Default `AdamW8bit` (choices: `AdamW`, `AdamW8bit`, `Prodigy`, `ProdigyPlusSF`, `SophiaH`, `SophiaG`, `Lion`, `Adafactor`, `StableAdamW`, `Shampoo`, `RAdam`, `AdEMAMix`).
- **Ppsf D Coef** (`ppsf_d_coef`) — Multiplier for the adaptive learning rate estimate (higher = more aggressive). Placeholder: {ppsf_d_coef} *(schema: Prodigy d-estimate coefficient)*. Default `1.0` (range 0.1 to 2.0, step 0.1).
- **Ppsf Eps** (`ppsf_eps`) — Numerical stability constant for the Adam denominator. Placeholder: {ppsf_eps} *(schema: Numerical stability term)*. Default `1e-08` (range 1e-10 to 0.0001, step 1e-08).
- **Ppsf Factored** (`ppsf_factored`) — Use low-rank approximations for the second moment to save memory. Placeholder: {ppsf_factored} *(schema: Factored second moment — saves memory (Adafactor-like))*. Default `True`.
- **Ppsf Prodigy Steps** (`ppsf_prodigy_steps`) — Freeze the adaptive step size after N steps (0 = never freeze). Placeholder: {ppsf_prodigy_steps} *(schema: Steps to run Prodigy before switching to Adam (0 = always Prodigy))*. Default `0` (min 0, step 100).
- **Ppsf Use Bias Correction** (`ppsf_use_bias_correction`) — Enable RAdam-style automatic warmup instead of manual LR warmup. Placeholder: {ppsf_use_bias_correction}. Default `False`.
- **Ppsf Use Stableadamw** (`ppsf_use_stableadamw`) — Scale updates using RMS normalization for built-in gradient control. Placeholder: {ppsf_use_stableadamw} *(schema: StableAdamW gradient scaling (RMS-based))*. Default `True`.
- **Safeguard Warmup** (`safeguard_warmup`) — Prevents Prodigy from over-estimating the learning rate early. Placeholder: {safeguard_warmup} *(schema: Prevent early training instability)*. Default `True`.
- **Use Bias Correction** (`use_bias_correction`) — Corrects initialization bias in Prodigy's moment estimates. Placeholder: {use_bias_correction} *(schema: Enable bias correction for better convergence)*. Default `True`.
- **Weight Decay** (`weight_decay`) — L2 regularization to prevent weights from growing too large. Placeholder: {weight_decay} *(schema: Weight decay for regularization)*. Default `0.01` (range 0 to 1, step 0.001).
<!-- schema-explainers:OPTIMIZER end -->

### Expert Features

<!-- schema-explainers:OPTIMIZER_EXPERT start -->
- **Adafactor Clip Threshold** (`adafactor_clip_threshold`) — Clip the RMS of parameter updates to prevent large jumps. Placeholder: {adafactor_clip_threshold} *(schema: Clip threshold for root mean square of updates)*. Default `1.0` (range 0.1 to 10.0, step 0.1).
- **Adafactor Decay Rate** (`adafactor_decay_rate`) — Exponential decay for Adafactor's running average of squared gradients. Placeholder: {adafactor_decay_rate} *(schema: Coefficient to compute running averages of square)*. Default `-0.8` (range -1.0 to -0.1, step 0.1).
- **Relative Step** (`adafactor_relative_step`) — Scale the learning rate relative to parameter magnitude. Placeholder: {adafactor_relative_step} *(schema: Scale LR by parameter magnitude (set LR to 1.0 when enabled))*. Default `False`.
- **Adafactor Warmup Init** (`adafactor_warmup_init`) — Use Adafactor's built-in warmup schedule. Placeholder: {adafactor_warmup_init} *(schema: Use warmup initialization (only allowed if relative_step=True and LR=None))*. Default `False`.
- **Ademamix Alpha** (`ademamix_alpha`) — Mixing factor between fast and slow EMA in AdEMAMix. Placeholder: {ademamix_alpha} *(schema: AdEMAMix alpha (mix factor))*. Default `5.0` (range 1.0 to 10.0, step 0.5).
- **Ademamix Beta3** (`ademamix_beta3`) — Slow EMA momentum coefficient for AdEMAMix. Placeholder: {ademamix_beta3} *(schema: AdEMAMix beta3 (slow momentum))*. Default `0.9999` (range 0.9 to 1.0, step 0.0001).
- **Ppsf Split Groups** (`ppsf_split_groups`) — Adapt step size independently for each parameter group (e.g. UNet vs TE). Placeholder: {ppsf_split_groups} *(schema: Calculate d independently per parameter group)*. Default `True`.
- **Ppsf Use Adopt** (`ppsf_use_adopt`) — Delay second moment update for better convergence with any β2 value. Placeholder: {ppsf_use_adopt} *(schema: Partial ADOPT implementation (delayed moment update))*. Default `False`.
- **Ppsf Use Cautious** (`ppsf_use_cautious`) — Promote parameter updates aligned with the current gradient direction. Placeholder: {ppsf_use_cautious} *(schema: Cautious updates — isolate values aligning with gradient)*. Default `False`.
- **Ppsf Use Focus** (`ppsf_use_focus`) — Improve noise handling at large step sizes (incompatible with factored mode). Placeholder: {ppsf_use_focus}. Default `False`.
- **Ppsf Use Grams** (`ppsf_use_grams`) — Separate update direction from momentum for sign-based updates. Placeholder: {ppsf_use_grams} *(schema: Sign-based updates aligning with gradient)*. Default `False`.
- **Ppsf Use Orthograd** (`ppsf_use_orthograd`) — Update weights using only the gradient component orthogonal to current weights. Placeholder: {ppsf_use_orthograd} *(schema: Use gradient component orthogonal to weights)*. Default `False`.
- **Ppsf Use Speed** (`ppsf_use_speed`) — Replace Prodigy's ratio with a momentum-based directional progress estimate. Placeholder: {ppsf_use_speed} *(schema: Simplified momentum-based Prodigy estimate)*. Default `False`.
- **Radam N Sma Threshold** (`radam_n_sma_threshold`) — SMA length threshold for RAdam's automatic warmup. Placeholder: {radam_n_sma_threshold} *(schema: Length of SMA threshold (Rectified Adam))*. Default `5`.
- **Shampoo Preconditioning Compute Steps** (`shampoo_preconditioning_compute_steps`) — Steps between Kronecker factor updates for Shampoo. ⚠️ Shampoo stores large preconditioner matrices — may OOM on 9B+ models. Placeholder: {shampoo_preconditioning_compute_steps} *(schema: Steps between preconditioning matrix updates)*. Default `1`.
- **Sophia Capturable** (`sophia_capturable`) — Enable CUDA graph capture for SophiaG (experimental). Placeholder: {sophia_capturable} *(schema: Enable CUDA graph capture (experimental, CUDA-only))*. Default `False`.
- **Sophia Hessian Distribution** (`sophia_hessian_distribution`) — Distribution for Hutchinson trace sampling vectors. Placeholder: {sophia_hessian_distribution} *(schema: Distribution to initialize Hessian)*. Default `gaussian` (choices: `gaussian`, `rademacher`).
- **Sophia Maximize** (`sophia_maximize`) — Maximize the objective instead of minimizing (SophiaG). Placeholder: {sophia_maximize} *(schema: Maximize objective instead of minimize)*. Default `False`.
- **Sophia Num Samples** (`sophia_num_samples`) — Number of random vectors for Hutchinson trace estimation. Placeholder: {sophia_num_samples} *(schema: Times to sample z for Hessian trace)*. Default `1` (range 1 to 10, step 1).
- **Sophia P** (`sophia_p`) — Gradient clipping threshold for SophiaH. Placeholder: {sophia_p} *(schema: Clip effective gradient (p))*. Default `0.01` (range 0.001 to 0.1, step 0.001).
- **Sophia Rho** (`sophia_rho`) — Hessian clipping threshold — controls per-parameter LR adaptation. Placeholder: {sophia_rho} *(schema: Hessian clipping threshold (rho))*. Default `0.04` (range 0.001 to 0.5, step 0.01).
- **Sophia Update Period** (`sophia_update_period`) — Steps between Hessian diagonal re-estimations. Placeholder: {sophia_update_period} *(schema: Hessian update period)*. Default `10` (min 1, step 1).
- **Stableadamw Kahan Sum** (`stableadamw_kahan_sum`) — Use Kahan compensated summation for higher precision weight updates. Placeholder: {stableadamw_kahan_sum} *(schema: Enable Kahan summation for high precision (StableAdamW))*. Default `False`.
<!-- schema-explainers:OPTIMIZER_EXPERT end -->

### Advanced Engine

<!-- schema-explainers:ENGINE start -->
- **Adaptive Targeting** (`adaptive_targeting`) — Periodically freeze LoRA layers that stopped learning, so late training concentrates on the hot ones. *(schema: LoRA adaptive layer targeting — periodically freeze LoRA modules that stopped learning, confining late updates to the ones still moving. A regularizer, not a speedup: frozen modules stay in the model, so step time is unchanged.)*. Default `False`.
- **Adaptive Targeting Config** (`adaptive_targeting_config`) — From the schema: Adaptive targeting parameters (preset reference + knob values). Default none.
- **Block Swap Config** (`block_swap_config`) — Offload specific transformer blocks to CPU to fine-tune VRAM usage. Placeholder: {block_swap_config} *(schema: Per-block-group CPU offload percentage (0-100). Keys are block group names from model topology.)*. Default none.
- **Cache Text Embeddings** (`cache_text_embeddings`) — Cache text encoder outputs in memory to avoid re-encoding. Placeholder: {cache_text_embeddings} *(schema: Cache text embeddings and offload text encoders to CPU (frees VRAM for training))*. Default `True`.
- **Ema** (`ema`) — Maintain a smoothed copy of weights for more stable outputs. Placeholder: {ema} *(schema: Enable Exponential Moving Average)*. Default `False`.
- **Ema Decay** (`ema_decay`) — How slowly the EMA shadow weights update (higher = slower). Placeholder: {ema_decay} *(schema: EMA decay rate)*. Default `0.999` (range 0.9 to 1.0, step 0.001).
- **Low Vram** (`low_vram`) — Offload the VAE to CPU after latent caching to free GPU memory. Placeholder: {low_vram} *(schema: Offload VAE to CPU after caching (disable to keep VAE on GPU for sampling speed))*. Default `True`.
- **Min Snr Gamma** (`min_snr_gamma`) — Reduces the contribution of 'easy' (low-noise) timesteps to the loss. SDXL only; hidden for every other family. Placeholder: {min_snr_gamma} *(schema: Min-SNR Gamma weighting (SDXL only; hidden for every other family))*. Default `5.0` (range 0.0 to 20.0, step 0.5).
- **Noise Offset** (`noise_offset`) — Adds a global brightness shift to training noise for better dynamic range. Not offered for HiDream-O1; refused by MiniMax-H3. Placeholder: {noise_offset} *(schema: Noise offset for dynamic range (not offered for HiDream-O1; refused by MiniMax-H3))*. Default `0.0` (range 0.0 to 0.2, step 0.005).
- **Offload To Cpu** (`offload_to_cpu`) — Move inactive model components to CPU RAM to free GPU VRAM. Placeholder: {offload_to_cpu} *(schema: Offload model blocks to CPU to save VRAM)*. Default `False`.
- **Radc Controller Enabled** (`radc_controller_enabled`) — Opt-in: let the held-out validation passes move the band table. Off by default for every model. Placeholder: {radc_controller_enabled} *(schema: Opt-in: after each validation pass, move the band table toward the noise bands whose held-out loss still falls, within bounds, and revert a change that makes validation worse; needs validation, the band_table noise sampler and 2 or more noise draws; off by default for every model)*. Default `False`.
- **Unload Text Encoder** (`unload_text_encoder`) — Remove the text encoder from GPU after embeddings are cached. Placeholder: {unload_text_encoder} *(schema: Delete text encoders after caching (max VRAM savings, disables live prompt encoding for sampling))*. Default `False`.
- **Validation Dataset** (`validation_dataset`) — A dataset to validate on instead of holding out images. Placeholder: {validation_dataset} *(schema: A dataset to validate on instead of holding out images; training then keeps every image)*. Default `""` (empty).
- **Validation Enabled** (`validation_enabled`) — Measures a loss on images training never sees, to compare settings. Off by default. Placeholder: {validation_enabled} *(schema: Measure a held-out loss during the run, for comparing training settings (images are held out of training))*. Default `False`.
- **Validation Every N Steps** (`validation_every_n_steps`) — Steps between validation passes. Placeholder: {validation_every_n_steps}. Default `500` (min 1).
- **Validation Holdout Fraction** (`validation_holdout_fraction`) — Share of the source images to hold out. Placeholder: {validation_holdout_fraction} *(schema: Share of the source images to hold out, unless a validation dataset is named)*. Default `0.15` (range 0.05 to 0.5, step 0.01).
- **Validation Noise Draws** (`validation_noise_draws`) — Noise draws per image, to measure how much the measurement itself varies. Placeholder: {validation_noise_draws} *(schema: Noise draws per image, to measure the measurement's own noise; a pass runs images × bands × draws forward passes)*. Default `1` (range 1 to 16).
- **Validation Split Seed** (`validation_split_seed`) — Seed of the split, independent of the training seed. Placeholder: {validation_split_seed} *(schema: Seed of the split; independent of the training seed)*. Default `0` (min 0).
- **Validation Timestep Bands** (`validation_timestep_bands`) — Noise bands per image. Placeholder: {validation_timestep_bands} *(schema: Noise bands per image; a pass runs images × bands forward passes)*. Default `8` (range 2 to 32).
- **Vram Safe Bucket Order** (`vram_safe_bucket_order`) — From the schema: Feed the largest aspect-ratio bucket first each epoch so the CUDA allocator reserves its peak segment up front; smaller buckets then reuse it. Eliminates the order-dependent fragmentation that makes reserved VRAM vary run-to-run and spill past the card. Order stays shuffled within each bucket. Disable for fully-random bucket order. Default `True`.
<!-- schema-explainers:ENGINE end -->

### Video Settings

<!-- schema-explainers:VIDEO start -->
- **Audio Loss Weight** (`audio_loss_weight`) — Relative weight of the audio loss term in the total loss. Default `1.0` (range 0.0 to 10.0, step 0.1).
- **Cfg Augment Scale** (`cfg_augment_scale`) — CFG-augmented training scale: learn the guided output the sampler actually produces. 1.0 = off, empty = the model's value. *(schema: CFG-augmented training scale: the loss is taken on (out + (s-1)*out_uncond)/s so the LoRA learns what the model produces UNDER guidance at sampling time; 1.0 = off, empty = the model's own value (1.0 = off for MiniMax-H3))*. Default `None` (range 1.0 to 10.0, step 0.5).
- **Expert Mode** (`expert_mode`) — From the schema: Which WAN 2.2 experts to train: both (dual, default) or a single noise expert (high or low) — single-expert loads ONE transformer, halving VRAM (ai-toolkit style). Default `both` (choices: `both`, `high`, `low`).
- **Expert Swap Mode** (`expert_swap_mode`) — From the schema: Dual-expert placement: auto, swap (1 expert on GPU + pinned CPU) or resident (both on GPU). Default `auto` (choices: `auto`, `swap`, `resident`).
- **Expert Switch Interval** (`expert_switch_interval`) — From the schema: Steps between high/low expert swaps (swap mode only). Default `1` (range 1 to 1000, step 1).
- **First Frame Conditioning Probability** (`first_frame_conditioning_probability`) — From the schema: i2v: fraction of steps that condition on the first frame (the rest train unconditional generation). Default `0.5` (range 0.0 to 1.0, step 0.05).
- **Frame Stride** (`frame_stride`) — From the schema: Sample every Nth frame so a window spans N× the motion at 1/N the effective fps (1 = native rate). The model is told the effective fps. Keep target_fps at 0/native when using stride. Default `1` (range 1 to 8, step 1).
- **I2V Image Dropout** (`i2v_image_dropout`) — From the schema: Chance of dropping the conditioning image (enables CFG for I2V). Default `0.1` (range 0.0 to 1.0, step 0.05).
- **Keyframe Marker** (`keyframe_marker`) — From the schema: LTX-2.5: mark the first latent frame as a keyframe so the model applies its keyframe embedding (training and previews). The regular diffusers pipelines and most ComfyUI graphs do not apply it; the DFR pipeline does. Default `False`.
- **Max Windows** (`max_windows`) — From the schema: Upper bound on tiled windows emitted per clip. Default `10` (range 1 to 999, step 1).
- **Num Frames** (`num_frames`) — From the schema: Max frames per clip (snapped to the family's frame rule at runtime). Default `81` (range 1 to 257, step 1).
- **Sigma Shift Audio** (`sigma_shift_audio`) — Audio sigma shift of the flow-matching schedule, coupled to the video clock. Empty = the model's own value. *(schema: Audio sigma shift of the flow-matching schedule, coupled to the video clock through one shared draw (empty = the model's own value, e.g. 3.0 for MiniMax-H3))*. Default `None` (range 0.1 to 50.0, step 0.5).
- **Sigma Shift Video** (`sigma_shift_video`) — Video sigma shift of the flow-matching schedule. Empty = the model's own value. *(schema: Video sigma shift of the flow-matching schedule (empty = the model's own value, e.g. 12.0 for MiniMax-H3))*. Default `None` (range 0.1 to 50.0, step 0.5).
- **Sliding Max Clip Seconds** (`sliding_max_clip_seconds`) — From the schema: Sliding mode: clips longer than this (seconds) fall back to tiled windows instead of one full-clip latent (0 = no limit; the frame ladder still caps the cached length). Default `0.0` (min 0.0, step 1.0).
- **Still Resolutions** (`still_resolutions`) — From the schema: Resolutions for F=1 STILL images when mixing stills + video datasets in one video job. Empty list means INHERIT from `resolutions`. Lets stills train at higher resolution than the video buckets for extra detail. Default `[]`.
- **Target Fps** (`target_fps`) — From the schema: Training frame rate (0 = use the model's native fps). Default `0` (range 0.0 to 60.0, step 1.0).
- **Temporal Coverage** (`temporal_coverage`) — From the schema: How the LoRA sees the whole clip: first (opening window only, default/backward-compatible), tiled (K windows per clip across epochs), sliding (Phase 2 — full-clip cache + random slice). Default `first` (choices: `first`, `tiled`, `sliding`).
- **Train Audio** (`train_audio`) — Jointly train the audio stream of an audio-capable video model. *(schema: Jointly train the audio stream (audio-capable models only))*. Default `False`.
- **Video Mode** (`video_mode`) — From the schema: Text-to-video or image-to-video (first-frame conditioning). Default `t2v` (choices: `t2v`, `i2v`).
- **Window Overlap** (`window_overlap`) — From the schema: Fractional overlap between tiled windows (0 = abutting). Default `0.0` (range 0.0 to 0.95, step 0.05).
<!-- schema-explainers:VIDEO end -->

### Sampling

<!-- schema-explainers:SAMPLING start -->
- **Sample Every N Steps** (`sample_every_n_steps`) — Generate preview images at regular intervals to monitor training progress. Placeholder: {sample_every_n_steps} *(schema: Generate samples every N steps (0 = disabled, independent from checkpoint save))*. Default `0` (min 0, step 50).
- **Sample Prompts** (`sample_prompts`) — From the schema: Prompts to generate at each sample interval. Supports [triggerword] and [captionprefix] wildcards. Default none.
- **Sample Skip First N Steps** (`sample_skip_first_n_steps`) — Skip generating samples during the initial N steps. Placeholder: {sample_skip_first_n_steps} *(schema: Skip sampling for the first N steps)*. Default `0` (min 0, step 50).
- **Sampling Min Free Vram Fraction** (`sampling_min_free_vram_fraction`) — From the schema: Skip a training sample if free VRAM is below this fraction of total. Prevents the sampling spike from spilling into Windows shared system memory (a freeze). Training continues uninterrupted. 0 = never skip. Default `0.15` (range 0.0 to 0.9, step 0.05).
<!-- schema-explainers:SAMPLING end -->

## What's next

A run this good is worth keeping — Template Selection's **Clone as New
Template** turns it into the starting point for the next dataset, so the
second attempt for this client and model starts from success instead of
memory. Watch it land in [`docs/jobs-guide.md`](jobs-guide.md).

## Where things live

The training form is driven by the model definition's own YAML plus the
shared base schema (`backend/app/engine/models/base.py`). An ordinary
scalar/list/object field added to either one appears in the form
automatically, with no frontend change — that's what the generated
reference above documents. It is not true for the screen's bespoke
controls: Model Selection, the dataset array, the target-layers picker,
block swapping and Adaptive Layer Targeting are each hand-built frontend
components (`target-layers-card`, `adaptive-targeting-card`, and special-
cased handling inside `training-dynamic-config.ts` for `datasets` and the
other array/object fields above) — adding or changing one of those needs
frontend work and its own tests, not just a schema edit. A queued job's full
configuration and step metrics are recorded in the app's database;
checkpoint state and the final LoRA file are filesystem artifacts under the
resolved output directory (some checkpoint metadata is also recorded in the
database) — both are surfaced together on the Jobs screen. See
[`docs/jobs-guide.md`](jobs-guide.md) for the database/disk split in full.
