# Perception graph: Phase 0–1 implementation plan

Implements `PERCEPTION_GRAPH_SPEC.md` (the spec of record) up to its Phase 1 local MVP. This file records the
choices the spec leaves open and where the spec meets what this repo already has (`PLAN.md`, the bundle schema,
the bake-off stages). Search the code for `TODO: [PERCEPTION-GRAPH]` for unfinished steps.

## Decisions (defaults; each can be revisited)

| Question | Choice for the MVP | Why |
|---|---|---|
| Canonical artifact types | **The bundle's layer schemas are the artifact types** (`bundle.faces@0.1` validates against `schema/bundle-0.1.schema.json#/$defs/layer/faces`), plus a few internal types (`media.v1`, `audio.wav.v1`, and `assets.v1`: keyframes and crops, merged into the bundle's `assets/`; since the objects split, `vocabulary.v1` and `object_tracks.v1`, what the objects steps pass each other). A bundle is a published *view* over committed artifacts (manifest + layer files), not a second format. | Acceptance criterion 9: the annotator and HyperStudy already read bundles. One schema, one validator. |
| Artifact encoding | JSON for v0.1 layers; Parquet/Arrow for heavy time series when the bundle moves to v0.2 (already planned there). Revised 2026-10-27: side files may be Parquet in v0.1 (the gaze heatmaps first), because every step now keeps its model's full output beside its layer. Layers stay JSON; moving an existing JSON side file to Parquet is still a v0.2 move. | Changing an existing file's encoding is a schema-version change on both sides; a new Parquet side file is additive (readers that do not know it ignore it), and the orchestrator checks Parquet at the format level, so it needs no pyarrow. |
| Time | Seconds (float, ms precision) in layers, as the bundle does today. `media.v1` records the container timebase, `r_frame_rate` vs `avg_frame_rate` and whether the stream is variable-rate, so the integer-µs mapping can be added without re-decoding. | Integer µs everywhere is a bundle major version; flagged as an open decision rather than smuggled in. |
| Scheduler | Custom asyncio coordinator + SQLite, as the spec recommends. The Prefect spike is dropped (2026-10-23): a survey of 17 frameworks found none that meets per-node environments, the Apple GPU, a private cross-run cache, cost caps and Windows together. | Every node runs in its own environment (py-feat, Parakeet-MLX, SAM 3 cannot share a lock), so a framework would mostly launch subprocesses; Prefect's task runners are per flow, not per task. |
| Native runner | `uv run --project envs/<env> python -m <module>`: one uv project per environment group (`PLAN.md` §4). The runner hashes the env's `uv.lock` into the cache key. | uv environments are cheap and locked; this is what the bake-off already does. |
| No containers | uv is the only runner, everywhere: this machine, cloud machines, lab servers (2026-10-24; the spec's OCI runner was built, never run against a real image, and removed). The annotator app bundles uv. | Every node installs with uv (pip and Hugging Face, plus pinned research code for some bake-off stages); the L4 cloud runs used plain uv environments and matched the Mac. Docker on macOS cannot reach the Apple GPU, images would be per platform anyway, and weights that are non-commercial or gated cannot go into a published image. Revisit (a CUDA image built from the same uv locks, weights fetched at run time) only if a node cannot be installed with uv, or cloud start-up time matters. Revisited 2026-10-25 for RunPod: an image of our own with the faces environment in it (6.8 GB) took 145 s to start on hosts that had not seen it, against about 30 s for uv to fetch the environment in the datacenter. So RunPod pods start from RunPod's cached PyTorch image with tools added (cloud/runpod/image: ffmpeg, rsync, uv, runpodctl; no environments, code or weights), and uv stays the only runner. |
| Cache identity | **One rule for every backend** (decided 2026-10-28, `Backend.identity`): a result's runner identity is hash(the code that runs, the runner, its accelerator, the platform), with no host or backend name. The code is what `code_files` sends another machine: the files git tracks in the node's directory, a script it shares with another node, the folders its runner names in `shares` (another node's code it imports), its uv project with its lock, and the node SDK. A node git cannot list is hashed from every file in those same folders (`unlisted_code_hash`). On this machine the files beside them that git neither tracks nor ignores count too (they run here, never elsewhere). The platform is the OS and architecture (`linux/amd64`, `darwin/arm64`) and the accelerator the runner's (`cpu`, `mps`, `cuda`); not the GPU model, driver or CPU. Where a result was made is in its usage (`ran_on`: place, title, platform) and `status --json`. Identities now begin with the platform (`linux/amd64/cuda:…`), which none before did (`native:…`, `ssh-gpu1:…`), so results cached before are made again once (accepted) and never misread. | A result made on a lab server is reused on a RunPod pod or under a second name for the same server, and a store made by a remote coordinator can be imported once that coordinator's copy lists its files (a checkout or the package's `RELEASE.json`; the copy `cloud/skypilot/launch.sh` stages has neither, so its keys are unlisted ones that match no other machine's; the copy `perception remote run` sends lists its files in a RELEASE.json of its own, so a remote coordinator's keys are this machine's for the same node placed on that host: Whole runs on a lab server, below). The lock pins every library, so two machines of one platform and accelerator differ by float rounding at most, which is accepted (the face node on a RunPod RTX A5000 was byte-identical to an AWS L4); a Mac and Linux stay apart (185 of 186 face tracks agreed). Before, a remote identity named its host and a native one had no platform. |
| Node protocol | Files, not sockets: the coordinator writes `request.json` into a fresh attempt directory; the node writes outputs under `out/` and `response.json`. The coordinator validates, hashes and commits. A node never writes into the store. | Atomic commit and safe crash recovery (criterion 3) fall out of it: an orphaned attempt can only write into its own directory. The same contract works over SSH/HTTPS later (stage inputs, run, collect). |
| Node SDK | `sdk/perception_node`: stdlib only, added as a path dependency of every env. Reads the request, resolves input paths, writes the response, maps exceptions to error codes (`transient`, `input`, `schema`, `privacy`, `licence`, `internal`). | Nodes stay plain scripts; no orchestrator code in model environments. |
| GPU budget on a Mac | One `gpu: exclusive` node at a time; `gpu: shared` nodes up to the free unified memory. | Measured: SAM 3 overlapping Sapiens2 pushed a 128 GB Mac into 45 GB of swap. |
| GPU budget on a machine with several NVIDIA cards | Each card is a device: one `gpu: exclusive` node per card (the largest free one that fits its runner's `minimum_vram_gb`), `gpu: shared` nodes on a card without one, within its memory (runners' minimums summed). The node sees its card alone (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES`, nvidia-smi's index). The card is also leased on its machine for the node's whole run (a `flock` on `~/.cache/hyperstudy-perception-gpus/<machine>-<index>`, a private folder of its own beside the host's root, whatever root a host was added with, so a coordinator on the server and one elsewhere meet there; not inside a root, since `~/.cache/hyperstudy-perception` also holds weights with no root's marker; shared or exclusive, taken by the wrapper that starts the detached node and held by the node's process for its whole run, which also writes who holds it; named for the machine too, since lab servers often share a home over NFS), so two coordinators (this Mac and the lab server, or two stores) never put an exclusive node on a card another's node holds: the second waits. A Mac, and a host probed before cards were recorded, stay one device (2026-10-28, run-anywhere Phase 3). | liquidswords2 has an RTX PRO 6000 (96 GB) and an RTX 3090 (24 GB): faces and asr ran together, one on each card, outputs identical to running them one at a time. |
| No step asks a GPU for more than it has | Three rules, each checked by measurement (2026-12-31). **1. A step's memory does not grow with what is in the input without a bound.** Speech transcript cuts a long recording at its pauses into pieces of at most 30 s (`piece_seconds`; `nodes/audio/asr/pieces.py`), so its memory is the same for any length; the length is chosen for accuracy, not memory, and the cuts depend on the recording alone, so a transcript is the same on every machine. Face tracks sizes its frame batch from the frame's size and the kind of device alone, for the least device it is meant for (a 24 GB card, half a 16 GB Mac's memory: 32 frames of 1080p on CUDA and 8 on a Mac, 14 of 4K on CUDA), so every machine a result is cached for chooses the same sizes (py-feat's values differ a little between batch sizes), and a device with less than they need is refused, saying what to lower; it tells py-feat how many faces to run through its two models a pass (`face_batch_size`, at most 256; `nodes/vision/face-track/sizing.py`): the number of faces in a batch is only known after detection. py-feat 2.1.6 cuts each frame's faces from that frame; 2.1.5 copied a whole frame for each face (cosanlab/py-feat#384). Gaze runs a frame's heads through Gaze-LLE at most 64 a pass (`models.MOST_HEADS`), Prosody scores an utterance over 30 s in equal windows and takes their mean (`odyssey.MAX_SAMPLES`; nothing else bounds an utterance), and Sound events runs PE-A-Frame's convolutional codec over 20 s sections of a piece, for one pass's frames, while its transformer still attends over the whole piece (`models.codec_in_sections`). The rest are bounded as they were: Body pose and Hands run one person a pass, Active speakers windows of at most 6 s, Speaker diarization pyannote's own windows, Sound events pieces of at most 140 s. **2. A step is told what it may fill, and held to it.** The scheduler puts `gpu_budget_gb` in the request: the whole card for a `gpu: exclusive` node, its runner's `minimum_vram_gb` (its booking, around which the nodes beside it are placed) for a `gpu: shared` one. `perception_node`'s `gpu_budget()` and `fit()` turn it into a count, and `keep_to_gpu_booking()` tells PyTorch the booking (less 0.7 GB for the CUDA context), so PyTorch gives back what it kept before it takes more and a node that needs more than it booked runs out itself, naming its booking, and takes nothing from a neighbour. **3. What a step booked is checked against what it held.** Every node on CUDA reports `gpu_held_gb` (the driver's count for its process), and PyTorch nodes `peak_gpu_gb` (reserved) and `peak_gpu_allocated_gb`; a shared node that held more than its booking gets a `task.memory` event saying so. Where a size chosen from memory changes the data, the layer's `producer.sizing` records it. A whole run's RunPod pod is a card with 24 GB or more (`pod_run.MIN_VRAM_GB`): Face tracks on the whole video held to 24 GB, and Sound events held to the 23.43 GiB of run a0e870's card, finished on liquidswords2, and run 518ae5 put the whole video through every step but the API ones on a pod with a 24 GB card (below). **A run a host could not start is refused before its inputs are sent**: `remote run` asks the host to plan the graph without the inputs first (`check`), so a step with no place there, a missing key, or weights it may not download is named in seconds, not after the video's upload. Not done: Object tracks has not run on CUDA (it needs the captions step's vocabulary), so its GPU memory is unmeasured; Sound events' sections and Prosody's windows are not measured on a Mac; a batch's face chips (0.75 MB a face) are still held together; the check before a run's inputs are sent names missing weights only on a host whose store is empty (a pod), as a step whose result is cached needs none and the inputs decide that; Face tracks has not run on a 16 GB Mac, whose sizes keep under the share of its memory Metal is said to give it; Face tracks builds every track sample's mesh and detail values as Python lists before it writes them (3.5 GB of RAM for this video's 42,558 faces); the people clustering distance (0.65) was chosen on py-feat 2.1.5's embeddings, and 2.1.6 aligns a face before ArcFace (1,604 people then, 1,940 now, unjudged); on a Mac a shared node gets no booking (the two nodes that size themselves do not need one: the transcript is fixed, and Face tracks has the GPU alone). | Run a0e870, a 45 minute 1080p video on a 24 GB card: the transcript asked for 68.79 GiB in one piece (33,972 encoder frames in one attention window) and the faces for 16.48 GiB, which is 711 faces x one float32 1080p frame (`frame[face_indices]` in py-feat's crop; measured alone: 17.69 GiB for 711 faces, 0.52 GiB kept). Transcript, word error rate against human transcripts on 11 TED talks / 5 podcast episodes / 4 earnings calls (liquidswords2): 30 s pieces 2.33 / 11.03 / 6.57 (the shipped function 2.38 / 11.10 / 6.48); 10 s 2.69 / 13.16 / 7.61; 60 s 2.93 / 11.23 / 7.11; 300 s chunks overlapping by 15 s 3.16 / 11.19 / 7.68; NeMo's local attention in one pass 2.78 / 11.26 / 8.32; a whole talk in one pass 2.89 (72 GB): the longer the pass, the more words left out (0.57% at 30 s, 1.33% at 60 s). A transcript takes about 100x real time at any length, so the length is not a speed setting. The same video on liquidswords2 (a 96 GB card), before and after the faces' crop was bounded and shared nodes were held to their bookings (runs 7dadb6, 73a4cc): Face tracks held 42.4 GB (39.5 in use) then 15.4 (11.7); Gaze 8.65 GB of a 4 GB booking (2.5 in use) then 3.83; Speaker diarization 2.96 (booked 2, now 4); Speech transcript 5.98 (booked 4, now 8); Active speakers 1.64 of 2, Body pose 1.58 of 4, Prosody 2.40 of 3. Every output of the two runs is the same bytes but the faces layer, which records its sizes. Measured alone on the same card, one pass against the bound: Gaze, 512 heads in a frame, 7.69 GB then 1.99 (heatmaps within 6.3e-5, every peak in the same cell); Prosody, a 120 s utterance, 12.12 GB then 1.93, and an hour-long one 1.93; Sound events, the whole step over the 45 minute soundtrack, 23.1 GB then 8.2 (PE-A-Frame's probabilities within 8.1e-5; 14,557 of 14,560 events the same, 3 moved by one 40 ms frame at the threshold), and held to the 23.43 GiB of run a0e870's card it ran out before the change. py-feat 2.1.6 and RAM (not GPU): its results come back as one block of memory, where 2.1.5's were ten, and against one block pandas answers a row's `fex.loc[row, columns]` by copying those columns of every row, which the node kept for each face (28.9 MB a face: 59 GB twenty seconds after detection, when it was stopped). The node now takes the columns once and then the rows (`face_detail.picked`), and reads the table by column, not `iterrows()` (which builds every row and column as Python objects: 7 and 9 GB for the 67,756 rows here): the step's peak RAM is 10.5 GB, 6 of them py-feat's detection, and its files are the same bytes either way. py-feat's own fix (cosanlab/py-feat#392, in 2.1.7, which the node now pins) was run with the node's old reads on the same video: no growth. Run 518ae5, the same video on a RunPod pod with a 24 GB RTX PRO 4000 ($2.66), every step succeeding on its first attempt and none over its booking, held / booked GB: Sound events 8.49 / 12, Speech transcript 5.62 / 8, Speaker diarization 2.60 / 4, Face tracks 15.01 of the whole card (11.68 in use), Active speakers 1.27 / 2, Body pose 1.26 / 4, Gaze 2.99 / 4, Prosody 2.04 / 4, Hands 0.65 / 2. |
| Weights | Nodes declare their weights (`hf://repo@revision`, size, gated, licence). `perception doctor`/`plan` report what is missing; `perception models pull` fetches. A run never downloads silently: a missing weight fails the plan. | Spec: never silently download large weights. |
| Secrets | Names only in YAML and requests (`secrets: [HF_TOKEN]`); values from, in order, the environment, the system keychain (`perception keys set`; names only in `keys.json`) and `~/.config/hyperstudy/*.env` files only the user can read (others are refused, not read). Passed only in the environment of a node that declares them; never written to run files or logs. The only places a value is written: the keychain, or `keys.env` (0600, in a 0700 folder) where there is no keychain (2026-10-25, keys.py). | Spec security section; the keys design doc. |
| Whole runs on a lab server | `perception remote run HOST GRAPH` (2026-10-29, run-anywhere phase 7, remote_run.py and remote_coordinator.py) starts the run's coordinator on HOST, detached (setsid), with its own store under the host's root (`coordinator/`), from a listed copy of the pipeline sent by content (`pipelines/<hash>`: the files git tracks in the folders the package carries, the orchestrator's source and pinned requirements, and a RELEASE.json listing them). Its steps run natively there, on cards leased against every coordinator (GPU leases above), each in an environment kept by its lock in that store (`envs/<env_key>`, the SDK left out and imported from the copy, as for steps placed on a host), so an edit elsewhere in the pipeline makes no new environment there. Imported outputs are checked against their types too. The run's id is chosen here and said first; starting it again attaches, or resumes a run whose coordinator is gone (another graph under the same id is refused, and never changes this machine's record of the run). `remote status`, `attach` and `fetch` reach it later; `fetch` imports the run and exports its bundle here from what it imported (never one the host kept), trusting nothing the host answers but what it checks (the host is shared): the graph, nodes and inputs are this machine's own record of the run; names must be the graph's nodes and paths the store's own layouts, and nothing comes back as a link; objects are checked against their hashes; a cache row is made only for a task whose key this machine computes itself (its node's identity on HOST, config, inputs' hashes), never replacing this store's; attempts are renumbered in this store, and `runner` and `ran_on` name HOST. A resume must bring the same inputs, by hash, here and there. What such runs made stays in the coordinator's store there only for the host's keep days (or until its disk is short, oldest first), as what the host keeps for steps does: removed at the next start there and by a sweeper the coordinator starts as it ends, which reads the host's retention on every pass (`holds/.retention`, which `hosts set` and each start write: a changed retention applies at once), never within 10 minutes of a run's end (so an attach or fetch right after it finds it), under a lock a start shares, never while a run is coordinated there; a run left running by a coordinator that died and was never resumed counts as ended once nothing has happened in it for the keep days; fetch a run before then. Before anything is sent: the graph's `policy.allow_upload` must name the inputs' kinds and every kind its steps make (HOST holds them all), with `--allow-uploads`; `local-only` / `placement: local` graphs are refused; places on RunPod, AWS or another host are refused (here and there). Keys: only those the steps declare, only to a host the user allowed (`hosts keys HOST on`, off by default, in hosts.json), over the SSH connection's stdin into the coordinator's memory (handed on through a pipe: no file, command line, log or environment variable there), then, as here, only into the environment of the steps that declare them; the host's own keys are never read. HF_TOKEN goes to the steps that declare it, like any key, until run-anywhere phase 5 narrows it to downloads. Checked on liquidswords2 (2026-10-29, OOO clip 1: decode, asr, diarize, faces, captions; $0.04): the run ended there 2.5 min after this machine's side was killed; decode, asr and faces fetched byte-identical to a run coordinated here with them placed on the lab, under equal cache keys, and cached in a re-plan here; HF_TOKEN only in diarize's environment and ANTHROPIC_API_KEY only in captions' (the coordinator, asr and faces had none); no key prefix in any of the 190,866 files under the host's root. | A run that outlives a closed laptop, with API steps included, needs the keys where the run is (decided 2026-10-28, RUN_ANYWHERE_PLAN.md). Running on HOST is consent for HOST itself, since every step is then local to it and `sends()` would see nothing leave. The RunPod key and AWS credentials are account-wide, so they never leave this machine. A key on the host is readable meanwhile by root and the same user's processes there (`/proc/<pid>/environ`): what the per-host yes agrees to. |
| Privacy | `privacy.external_upload` per node and per data kind (video, audio, face crops, transcripts, embeddings). A graph's `policy.privacy: local-only` makes any node that needs upload a plan error. A whole graph run on a cloud machine (`cloud/skypilot/`) is outside this check: the clip is sent only when named at launch. | Copyrighted stimuli: Anthropic and OpenAI were approved for the bake-off clips, and OOO clip 2 for our own temporary AWS machines (2026-10-23). |
| CLI name | `perception` (the spec's sketch); package `hyperstudy-perception`. Replaces the `ptrack` placeholder. | Final name is still an open decision. |

## Phase 0 — contracts

1. Graph IR: YAML → validated model (pydantic): inputs, outputs, policy, nodes, `$inputs.x` / `$nodes.n.out`
   references, topological order, cycle and type checks against node manifests.
2. Node manifests: `nodes/<namespace>/<name>/manifest.yaml` (id, version, inputs, outputs with artifact types,
   runners, resources, execution, privacy, licence, weights, secrets). A registry loads them all.
3. Artifact types: a registry mapping type ids to validators (JSON Schema refs into the bundle schema, or a
   file-shape check for binaries).
4. `perception graph validate`, `perception plan --explain`.
5. ~~Prefect spike~~: dropped after the framework survey.

## Phase 1 — local MVP

1. Content-addressed store: `store/objects/sha256/ab/cd…` (files) and tree objects for directories; artifact
   records (type, hash, size, producer task) in SQLite. Atomic publish: write to a temp path, fsync, rename.
2. Run state: runs, tasks (pending, ready, leased, running, succeeded, cached, failed, canceled), attempts,
   leases with expiry and heartbeat, events log. Resume reclaims expired leases.
3. Cache: key = hash(manifest id@version, runner identity (the code that runs with its env lock and the SDK, the
   accelerator, the platform: Decisions, Cache identity), canonical config,
   input artifact hashes, artifact schema versions, partition); a hit whose objects all exist marks the task
   `cached`.
4. Coordinator: asyncio loop; ready = all inputs committed; placement by runner eligibility and resources;
   retries with backoff for `transient` only; `max_cost_usd` reservation (zero for local nodes).
5. Backends: native subprocess (uv), behind `probe_capabilities / estimate / stage_inputs / submit /
   poll / cancel / collect / cleanup`.
6. `perception doctor` (OS, CPU, RAM, Apple GPU / CUDA / VRAM, uv, ffmpeg), `run`, `status`, `logs`,
   `resume`, `rerun --from`, `artifacts`, `export --format bundle`.
7. Nodes: `core.decode` (probe, sha256, timebase, shots, keyframes, 16 kHz mono audio), `vision.face-track`
   (py-feat + ArcFace clustering, from `pipeline/bakeoff/faces`), `audio.asr` (Parakeet-MLX on Apple silicon,
   NeMo Parakeet on CUDA, + pyannote diarization), all emitting bundle layers.
8. Tests: graph validation, cache keys, a crash mid-run (kill the coordinator, resume, no partial artifacts), a
   transient failure retried, a schema failure terminal, independent nodes in parallel, a changed config re-running
   only descendants. Fake nodes for scheduler tests; the three real nodes on the NES clip as an integration run.

## Status (2026-10-23)

Done and tested:
- **Contracts.** The graph IR with typed references, config, cycle and privacy checks (`graph validate`). Node manifests. Artifact types (bundle layers, `media.v1`, `audio.wav.v1`, `assets.v1`).
- **Store and state.** A content-addressed store that keeps file names. SQLite run state with numbered migrations.
- **Coordinator.**
  - Leases, and adopting the attempts a dead coordinator left.
  - Retries for transient errors only.
  - CPU, memory and GPU admission.
  - The budget cap.
  - Atomic publication.
  - `rerun --from`.
- **Native and self backends**, plus `doctor`, `plan` (placement, cache, missing weights and secrets, spend), `run`, `status`, `logs`, `resume`, `rerun`, `cancel`, `artifacts` and `export --format bundle`.
- **Tests:** 17 pytest (`orchestrator/tests`), covering acceptance criteria 2–5 and 7–8 with real processes, including killing the coordinator mid-run.
- **Nodes on the NES clip.** All three reproduce the bake-off:
  - `core.decode`: 36 shots, the same boundaries; 17 s.
  - `audio.asr`: Parakeet MLX; 81 of 81 words identical; 5 s.
  - `vision.face-track`: py-feat on MPS; 20 tracks with identical boxes and the same 8 people as the current bake-off code; 62 s.
- **Export.** The exported bundle passes `validate.py`. The bake-off's NES bundle has 14 people because it came from the Oct 21 clustering, before the two-pass anchor clustering.

Not done:
- ~~**OCI backend.**~~ Removed 2026-10-24: uv is the only runner (see the decisions table).
- **CUDA runner** for ASR (faces has one: native on Linux, first run 2026-10-24).
- **`perception models pull`.**
- ~~**Cloud backend in the coordinator.**~~ Done 2026-10-24: `perception cloud on` offers nodes with a CUDA runner the
  place `cloud:cuda`, a g6.2xlarge (L4, 8 vCPUs) started for the node through SkyPilot and deleted after it. It is the
  SSH backend for one attempt: the driver starts the machine (sky.yaml: no laptop credentials, only perception-node),
  makes an OS shutdown terminate it, probes it, runs guard.sh before anything is sent, and deletes it whatever happens.
  The price for the whole deadline (20 minutes plus the video's length) is reserved; the time the machine existed is
  charged (at most the deadline once the machine's own shutdown is set; all of it before). If SkyPilot cannot
  delete the machine, the driver terminates its instance through EC2; a machine with no shutdown set that neither could
  delete fails the attempt without a retry, naming it. Whole graphs still run through `cloud/skypilot/launch.sh`.
- ~~**RunPod.**~~ Done 2026-10-25: `perception cloud on runpod` (an account, credit and `RUNPOD_API_KEY`) offers the place
  `runpod:cuda`: a Secure Cloud pod in the US, Canada or Europe, the cheapest free GPU of sixteen with at least 20 GB, Ampere, Ada
  or Blackwell ($0.25–1.19/h; widened 2026-10-25 after US capacity for the first seven ran out for minutes at a time),
  through RunPod's REST API directly (SkyPilot would copy `~/.runpod/config.toml` to every machine, AWS ones too). The
  key stays in the driver's process; the pod gets a key made for the attempt, its own disk only (no volume: the inputs
  go with it), and a start command that sets its removal at the deadline before anything else runs (`runpodctl` with
  its pod-scoped key, which can remove that pod and no other, nor list the account's). cloud/runpod/guard.sh checks that
  removal is running, the pod's own key is refused by the API and no account config is there. Deleted at the end and
  checked gone (404); a create with no clear answer (a 5xx, a timeout, a cancel) is looked for by its name; a launch
  also deletes perception pods past the deadline in their names. Reserved at the dearest GPU's price for the deadline, charged at the pod's own price. First
  real run, the face node on a 120 s synthetic video: an RTX A5000 at $0.27/h, 2 min 6 s in all (launch 22 s, setup 22,
  prepare 60, run 13), about $0.01, its output byte-identical to the AWS L4's. Uploads from this laptop: 4 MB/s on one
  stream, 6.6 MB/s on four.
- ~~**Nodes on a lab server.**~~ Done 2026-10-24: `perception hosts add NAME USER@HOST` records a machine reached over SSH
  (probed once: platform, cores, memory, each GPU, uv, ffmpeg), and its places (`ssh-NAME:cuda`) join each node's options.
  Environments on a host are kept by their lock (`envs/<key>`: the env's pyproject.toml and uv.lock, and the SDK's
  project file), shared by every node and code version with that lock; the SDK is left out of them and imported from
  the code's own folder (PYTHONPATH), so a shared environment never runs another version's SDK (2026-10-28).
  A local driver process per attempt (`remote_driver.py`) sends the node's git-tracked code and its inputs (by content:
  once per host), starts it detached in its own session, streams its log, and brings out/ and response.json back, so
  the coordinator's cancel, adoption and publication are unchanged. Sending inputs is an upload: the graph's
  allow_upload and the run's --allow-uploads apply. Checked with a stand-in ssh (tests/test_remote.py) and the real
  decode node through it: outputs byte-identical to a local run.
  Since 2026-10-28 a node's outputs also stay on the host, filed with its inputs under the hashes this machine's store
  gives them (`keep_outputs`, after the host checks its bytes against them), so the next node there is not sent them
  again. Like the inputs, they stay in the host's private root between runs (face embeddings and transcripts among
  them), but not indefinitely (2026-10-29): inputs and outputs alike are removed once no step has used them for 7 days
  (per host: `hosts add/set --keep-days N`), or, while the host's disk has less than 20 GB free (or a tenth of it, if
  less; `--min-free-gb`), unused longest first; never while a step holds them (`holds/<sha256>/`, taken under the
  host's `objects.lock`). The rule is applied by each attempt there and, so that a host used once is cleaned too, every
  hour by a sweeper the attempts start on the host (until nothing is kept there; a host that restarts has none until
  its next attempt, so its objects can then outlive the 7 days). `perception hosts clean NAME` removes everything kept there at once; `--expired` only what
  those rules remove.
- **Windows.** Untested.

### Phase 2 progress (2026-10-23)

- **First API node, `vlm.shot-captions`.** Claude Haiku 5.5 with the face roster, as chosen in the bake-off. It refines decode's shots layer, and export takes the downstream version. It also writes the on-screen text layer.
  - On NES: 36 calls, $0.0215, 161 s.
  - The calls run in order, because each shot's prompt carries the roster and the previous caption. A Message Batch (50% off) would mean dropping that chaining, which is a quality decision still open.
- **Cost estimates.** A manifest declares `cost: {usd, per: shot|minute|run, input}`. The estimate is reserved against `max_cost_usd` before the node starts, and the run is charged what the node reports (`usage.usd`).
- **Upload permissions per data kind.** `policy.allow_upload` names each kind that may leave the machine: video, audio, frames, faces, transcript or embeddings. A node that uploads anything else is a graph error.
- **Deterministic stored layers.** The SDK no longer writes the run time or timings into layer content; export adds them to the bundle's copy. Rerunning decode on NES now leaves ASR, faces and captions as cache hits.
- **`rerun --no-cache` forces only the named node.** Downstream nodes rerun only if its outputs changed.
- **The node SDK is part of each native node's cache identity.**
- **Tests:** 33 (`orchestrator/tests`).

### First cloud runs (2026-10-24)

SkyPilot on AWS us-east-1 (`cloud/skypilot/`), always through `launch.sh`:
- **Credentials.** No laptop credentials are copied to the machine, and its only role is `perception-node`, which can end `perception-*` machines and do nothing else (`sky.yaml`, `iam-perception-node.json`). `guard.sh` checks both on the machine and fails the job otherwise.
  - The first runs below used `remote_identity: NO_UPLOAD`. On AWS that only skips copying credential files: SkyPilot still attached its default `skypilot-v1` role, which has EC2 and S3 full access. The guard caught it on 2026-10-24. CloudTrail shows the role was used only for SkyPilot's own autodown (describe and terminate calls).
- **Uploads.** The workdir is a staged copy of the files git tracks, nothing untracked (`.gitignore` does not cover every image, crop or bundle folder a working copy can hold). A clip is sent only when named with `--env CLIP_SRC=...`.
- **Wall-clock limit.** `MAX_MINUTES` (default 60) deletes the machine whatever the job is doing.
- **Deletion.** Every machine is deleted after its job: `sky down` when `launch.sh` exits, idle autodown, and a shutdown deadline that terminates the instance (`launch.sh` sets on-demand machines to terminate, not stop, on shutdown).

- **CPU smoke test** (`smoke.yaml`, spot `m6i.large`): decode of a synthetic 2-minute video, 11.8 s. The machine deleted itself 40 s after the job.
- **First NVIDIA run** (`gpu-faces.yaml`, `graphs/faces.yaml`, OOO clip 2): on-demand `g6.xlarge` (L4, 4 vCPUs, driver 580, torch 2.14.1+cu130). There was no L4 or A10G spot capacity in any us-east-1 zone, and the account's G spot quota is 0 in other regions. About $0.12.
  - The face node ran on its new CUDA runner. Against the Mac's run: 185 of 186 tracks match (median box IoU 0.994), the same 52 shots, 97.9% agreement on which tracks are the same person, and 18 people in both. The Mac left 31 tracks unassigned and the L4 21: tiny numeric differences move borderline tracks across the clustering threshold.
  - Timing: decode 43 s (Mac 15 s); faces 141 s (detection 106 s), against 95 s on the Mac (detection 76 s). The batch size was the default 32, and GPU utilisation was not recorded. Next: record utilisation, sweep the batch size, and try a machine with more vCPUs, to find what limits it.
- **What limits the face node on an L4** (`gpu-tune.yaml`, g6.2xlarge, 8 vCPUs, OOO clip 2, 2026-10-24, about $0.40).
  - **Frame decoding in the detector's process was the bottleneck.** With `num_workers: 4`, detection took 57 s
    instead of 99 s, and the whole face node 87 s instead of 128 s, faster than the Mac (95 s).
  - **The thread count was a smaller factor.** Ray sets `OMP_NUM_THREADS=1` for SkyPilot jobs. At 8 threads, detection
    took 99 s instead of 110 s.
  - **Batch size barely matters:** 8, 16 and 32 are within 3 s of each other, and 64 runs out of GPU memory, because
    py-feat feeds whole 1080p frames.
  - **Output.** Workers do not change it: the boxes are byte-identical. Batch size changes boxes very slightly (GPU
    kernels depend on batch shape), with the same 189 tracks and 18 people. Batch size is in the cache key.
  - **Still idle.** The GPU is idle about 40% of the run: model loading, and thumbnails and crops cut by ffmpeg on the
    CPU. `num_workers` now defaults to 4 where workers fork (#4). Next: GPU frame decoding (torchcodec on CUDA).
- **Thumbnails.** Each person's crop is chosen among shortlisted faces on exposure, colour cast, blur and blown-out pixels (`thumbnails.py`), instead of size and frontality alone (which picked a red-lit face on clip 2).

### Phase 3: the bake-off's other models as nodes (from 2026-10-27)

Only four of the bake-off's capabilities had become nodes: decode, asr, face-track and shot-captions. The rest are
ported one node at a time, each with the model the bake-off chose (PLAN.md §4) and writing the layer the annotator
already draws (`pipeline/bundle/convert_bakeoff.py`'s `*_layer` functions). The order follows what each one reads:

1. Wave 1: bodies, diarization, sounds, waveform, the face detail output (in face-track, not a new node), and gaze
   from faces.
2. Wave 2: speakers (LR-ASD, recomputed on Parakeet's diarized transcript), hands, facing and objects.
3. Wave 3: gestures, prosody, gaze with objects, and asr on CUDA (NeMo, a native runner).

- **`vision.body-pose` (bodies).** RTMW-l 384x288, plus YOLOX-m, the person detector RTMW needs because it is
  top-down. Both run through rtmlib on ONNX Runtime, in the new `envs/vision`: CoreML (MLProgram) on a Mac, CUDA via
  onnxruntime-gpu on Linux, or CPU.
  - On OOO it matches the bake-off's `pose_rtmw.json` exactly: 244 tracks, 185 linked to faces, all 3136 samples
    matched, keypoint difference 0. It took 114 s for the 119 s clip on CoreML (the bake-off took 103 s), plus 16 s
    to load.
  - The CUDA runner is not yet run on a GPU.
- **Weights from a URL.** A model's `source` may be an https URL with its `sha256`. The node fetches the file into
  one shared cache keyed by that sha256 (`perception_node.weights`), and checks it before use. `plan` lists such a
  file as a download until it is in the cache.
- **Follow-up: weights we host or bake into the image (to revisit).** Weights are keyed by sha256, so a copy we
  host, or one already in the cloud image's `PERCEPTION_WEIGHTS`, is the same file to every node. `fetch()` could try
  our mirror before the source. A cloud run could then start with no download, so a pay-per-use GPU isn't billed
  while weights arrive. The mirrorable models are already listed in PLAN.md §4.
