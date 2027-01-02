# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- The whole training kit: self-play, network training, parameter tuning, ablations and a Stockfish gauntlet (#9)
- UCI support, so the engine can finally sit down in your favourite chess GUI (#8)
- A new search in C that looks at over three million positions per second, on one core or several (#7)
- The engine went to school and was its own teacher: a neural evaluation, learned from 45 million positions of self-play, no human games needed (#6)
- New floorboards: a C core with bitboards that counts millions of positions before your coffee cools (#5)
- Pull up a chair: `python play_match.py` puts a board in your browser, where you can play the engine, challenge its younger selves or just watch them argue (#4)
- The engine takes its seat: v16 plays a whole game in five seconds, and `python -m chess_engine.play` lets you find out how that feels from the other side (#2)
- A match runner that puts any two agent files at the board, swaps colours and keeps an eye on the clock (#2)
- The family album: versions 1 to 15 plus variants A and C, all still playable (#2)
- Docs on every pruning trick and on the reinforcement learning runs, including the honest bit where 9,000 training games ended in a polite draw with the hand-set weights (#2)
- An MIT license, so everyone may join the game (#2)
- Tests that count every legal move against the published numbers, so no knight goes missing (#2)
- The board is set up: package skeleton, issue and pull request templates, and a changelog that keeps score (#1)

### Changed
- v16 hands over the throne after a friendly 29.5 to 0.5 and moves in with the other versions (#7)
- `chess_engine.play` now takes `--seconds` per move instead of `--clock`, and tells you what it thinks of your position. Sorry in advance (#7)
- The match runner can start from random openings, so rematches are not reruns (#7)
