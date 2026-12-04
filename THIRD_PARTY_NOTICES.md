# Third-party notices

The repository is under the Apache License 2.0 (`LICENSE`). The parts below
come from other projects and keep their own licenses.

## In this repository

| Path | From | License |
| --- | --- | --- |
| `environments/nethack/vendor/netplay/` | [NetPlay](https://github.com/CommanderCero/NetPlay) at `6acb90d`, with the changes listed in `environments/nethack/vendor/PROVENANCE.md` | MIT, in `environments/nethack/vendor/netplay/LICENSE` |
| `environments/nethack/vendor/nle/` | [NLE](https://github.com/facebookresearch/nle): `nethack/actions.py` is an unchanged copy; the other files are a stand-in for the `nle` package that holds a few constants from NLE's headers | NetHack General Public License, in `environments/nethack/vendor/nle/LICENSE` |
| `environments/nethack/vendor/nle_shim_data/` | tables generated from the NetHack source and data of the [NetHack fork](https://github.com/liujonathan24/NetHack) | NetHack General Public License |
| `wiki/snapshot.json`, `environments/nethack/wiki/snapshot.json` | extracts from 105 pages of [NetHackWiki](https://nethackwiki.com), by its contributors; each entry's `title` is the page it comes from | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `environments/nethack/nethack_harness/prompt/balrog_achievements.json` | the progression table of [BALROG](https://github.com/balrog-ai/BALROG) (Paglieri et al., ICLR 2025) | MIT |
| `vendor/verifiers_1985/loaders.patch` | a diff of [verifiers](https://github.com/PrimeIntellect-ai/verifiers) pull request 1985 | MIT |

The other directories under `environments/nethack/vendor/` (`gradio/`,
`nle_language_wrapper/`, `tools/`) were written for this repository and carry
no upstream code.
`nle_language_wrapper/` reproduces the behaviour of one function of
[nle-language-wrapper](https://github.com/ngoodger/nle-language-wrapper) (MIT).

The wiki extracts stay under CC BY-SA 3.0: anyone who passes them on or changes
them must credit NetHackWiki and keep that license.

## Not in this repository, but used with it

| What | Where it comes from | License |
| --- | --- | --- |
| the NetHack engine library (`libnethack.so`) and game data | built from the [NetHack fork](https://github.com/liujonathan24/NetHack), a modified NLE 0.9.0 / NetHack 3.6.6, through [NetHack-engine](https://github.com/liujonathan24/NetHack-engine) | NetHack General Public License |
| `nethack_core`, `nethack_interface` | [NetHack-engine](https://github.com/liujonathan24/NetHack-engine) | Apache 2.0 |
| CodeHack | [liujonathan24/codehack](https://github.com/liujonathan24/codehack), a fork of [BartekCupial/codehack](https://github.com/BartekCupial/codehack), installed in the game image | MIT |

A wheel or image built from this repository that carries `libnethack.so` and
the game data (the Prime Hub wheel of `environments/nethack`, the
`nethack-play` game image) is covered by the NetHack General Public License for
those files. Their source is the NetHack fork at the commit the build pins.
