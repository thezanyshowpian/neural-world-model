# Neural World Model

A game that exists only inside a neural network: an action-conditioned diffusion world model
(in the style of GameNGen and DIAMOND) of an Atari game that has no world model yet. Every frame
is generated from the previous frames and the player's keypress, at interactive speed, and the
goal is to stay coherent for a full minute of play while keeping the model as small as possible.

- [DECISIONS.md](DECISIONS.md): what we have decided and why
- [research/](research/): everything we have found so far (game choice, policies, speed benchmarks)
- [src/](src/) and [tests/](tests/): the code (gameplay policies, speed benchmarks; model to come)

Setup: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then
`.venv/bin/python -m pytest tests`.

Candidate games: Enduro and River Raid (see research/game-choice.md).
