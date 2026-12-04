# NetHack-Hub

The **verifiers / Prime Intellect environment + LLM harness + research/eval
tooling** for training and evaluating language-model agents on NetHack.


## Running experiments

Experiments on Prime run the verifiers `nethack` env, published on the Prime
Environments Hub as [`jonathanliu/nethack`](https://app.primeintellect.ai/dashboard/environments/jonathanliu/nethack)
(version 0.0.87, verifiers 0.4.0). There are two ways to run it. Both play the same game in
the same Prime boxes, so their results are comparable.

```
nethack-plus explore -n 5 ...        vf-eval nethack --env.taskset.* ...
        │  writes one vf-eval config         │
        │  per skill library, runs them      │
        └───────────────┬────────────────────┘
                        ▼
         verifiers `nethack` env (Hub: jonathanliu/nethack)
           mode = single | explore
                        ▼
         Prime inference  +  Prime boxes running the nethack-play image
```

Both need Prime credentials: `prime login` or `$PRIME_API_KEY`.

### Option 1: the `nethack-plus` CLI

Use this for experiments. It pins the env and the game image. It runs
the skill libraries side by side and prints the estimated cost and the
wallet balance before it starts. Afterwards it reports per-seed and overall
results and the cost. See [`tools/nethack_plus/README.md`](tools/nethack_plus/README.md).

```bash
uv tool install "nethack-plus @ git+https://github.com/liujonathan24/NetHack-hub.git#subdirectory=tools/nethack_plus"

# 5 seeds, 1 run each, up to 15 explore attempts per run (3 at a time), both libraries, map revealed
nethack-plus explore -n 5 -r 1 -a 15 -p 3 --skills netcore,codehack --full-vision

# the same games played once each, 10 runs per seed
nethack-plus single -n 5 -r 10 --skills netcore,codehack --full-vision

nethack-plus status  runs/<name>     # live games
nethack-plus summary runs/<name>     # per run, per seed, overall, cost
```

The default model is `deepseek/deepseek-v4.1-flash-1017`; change it with `-m`.

#### Prime Agent and Claude Code

`--harness` picks the program that plays. The model is still `-m`, a Prime inference model.

| `--harness`          | What plays |
| -------------------- | ---------- |
| `nethack` (default)  | a plain tool-calling loop; works with every model |
| `prime_agent`        | [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent); it calls the skills from its IPython kernel |
| `claude_code`        | Claude Code; it sees the skills as `mcp__nethack__*` tools |

Each harness installs itself in the agent's box, so nothing else needs to be set up.

```bash
nethack-plus single -n 5 -r 1 --harness prime_agent
nethack-plus single -n 5 -r 1 --harness claude_code
```

#### Comparing models, harnesses and metrics

Give each run a `--name`, then put the runs side by side. The reward is `balrog_min`;
`--metrics` takes any metric of the env (`balrog_max`, `max_dlvl`, `max_XL`, `game_turns`,
`died`, `ascended`, `calls_graded`, `explore_run_score`, ...).

```bash
nethack-plus single -n 5 -r 1 -m deepseek/deepseek-v4.1-flash-1017 --name flash
nethack-plus single -n 5 -r 1 -m z-ai/glm-5.3 --name glm
nethack-plus single -n 5 -r 1 -m z-ai/glm-5.3 --harness prime_agent --name glm-prime-agent

nethack-plus compare runs/flash runs/glm runs/glm-prime-agent --metrics balrog_min,balrog_max,max_dlvl,max_XL
```

### Option 2: verifiers directly

Use this for one-off runs or for settings the CLI has no flag for. Every
taskset field is documented in the env's README on the
[Hub page](https://app.primeintellect.ai/dashboard/environments/jonathanliu/nethack), or with
`prime env inspect jonathanliu/nethack@0.0.87 README.md` (`num_seeds`,
`max_calls`, `tune`, `skill_library`, `mode`, `attempts`, `parallel`,
`chooser`, ...).

`vf-eval` is in verifiers 0.4.0. verifiers 0.4.1 replaced it with `vf-run`,
which has no resume and no push, so install 0.4.0 with the env.

```bash
uv pip install "nethack @ https://hub.primeintellect.ai/jonathanliu/nethack/@45c2ed0d/nethack-0.0.87-py3-none-any.whl" "verifiers==0.4.0"

# single games
uv run vf-eval nethack \
  --env.agent.harness.id nethack --env.agent.runtime.type prime \
  -m deepseek/deepseek-v4.1-flash-1017 -n 5 -r 1 \
  --env.taskset.max-calls 500 --env.taskset.skill-library netcore

# explore: up to 15 attempts per run, 3 at a time
uv run vf-eval nethack \
  --env.agent.harness.id nethack --env.agent.runtime.type prime \
  -m deepseek/deepseek-v4.1-flash-1017 -n 5 -r 1 \
  --env.taskset.mode explore --env.taskset.attempts 15 --env.taskset.parallel 3 \
  --env.max-concurrent-agents 3
```

`--env.agent.harness.id prime_agent` or `--env.agent.harness.id claude_code`
plays with Prime Agent or Claude Code in place of the default loop.

The vision defaults are opposite. The env's default `tune` is
`{"reveal_map": 1.0}`, which reveals the whole map, and
`--env.taskset.tune '{}'` turns fog of war back on. The CLI's default is
fog of war, and `--full-vision` reveals the map. Any CLI run can be repeated
with plain vf-eval: each run directory holds the config it ran,
`runs/<name>/<library>/config.json`, and
`vf-eval @ runs/<name>/<library>/config.json` runs it again.

## Dependencies

This repo depends on the NetHack engine, the repo
[`NetHack-engine`](https://github.com/liujonathan24/NetHack-engine), and
imports it under the `nethack_core` namespace. 

```
NetHack-engine  (nethack_core)  <-- external dependency (the fork engine + ctypes binding)
        ▲
        │ imports
NetHack-Hub     (this repo: environments/nethack, approaches/, tools/, docs/)
```

The env sources `nethack_core`, the default set of skills, from the engine package as well.

## The default task

The env runs the **standard full NetHack ascension game** (`nethack.GameSpec` /
`FULL_GAME_SPEC`). `nethack_harness/curriculum/` is kept as an empty
seam for a future six-floor "primitives" curriculum that depends on unmerged
fork hooks.

## Prime Hub deploy

The env deploys to the Prime Hub as a wheel that carries the engine `.so` + data
files (`hatch_build.py` build hook + the `artifacts` / `force-include` config in
`environments/nethack/pyproject.toml`).

## License

This repository is under the [Apache License 2.0](LICENSE). It also carries
parts of other projects under their own licenses (NetPlay, an NLE file, tables
generated from NetHack, NetHackWiki extracts, BALROG's progression table);
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) lists each one. The NetHack
engine it runs on is under the NetHack General Public License.
