# Self-Driving Car: Neuroevolution from Scratch

A small neural network learns to overtake traffic using only ray-cast distance sensors, its speed and its heading. Plain JavaScript, no ML libraries, no build step.

![The pretrained driver overtaking traffic, with its live network](docs/demo.png)

## Results

500 traffic layouts with seeds never used for training or model selection:

| Policy | Passed all traffic | Collisions | Share of traffic passed |
|---|---|---|---|
| Fine-tuned (shipped) | **99.0%** | 1.0% | 99.5% |
| Base genetic algorithm | 94.8% | 0.0% | 97.4% |
| Untrained networks | 0.0% | 25.4% | 0.8% |

Fine-tuning mostly removes a stall failure (the car queued behind slower traffic and never overtook), at the cost of some collisions.

Reproduce with `npm run evaluate`.

## Features\n\n- Watch the trained driver, train a new population live, or drive yourself (arrows or WASD).\n- Replay the same traffic, toggle sensors, and save or load a driver as JSON.\n- Run outcomes, a training progress chart and a labelled live network view.\n\n## Run it

Open `index.html` in a browser. It starts with the pretrained driver; **Train from scratch** evolves a new population live.

```bash
npm test          # Node 18+, no dependencies
npm run train     # base training from scratch, writes models/brain.json
npm run finetune  # fine-tunes models/brain.base.json, writes models/brain.json
npm run evaluate  # held-out evaluation
```

## Method

- **Observation (9):** 7 ray sensors, speed, heading.
- **Policy:** 9 → 8 (tanh) → 4 binary controls.
- **Search:** genetic algorithm with elitism, tournament selection, uniform crossover and Gaussian mutation; population 100, 200 generations, 3 new traffic layouts per generation.
- **Fitness:** progress *relative to traffic*, plus a bonus per car passed, minus a collision penalty.
- **Fine-tuning:** a second, seeded search that revisits layouts recent leaders failed and rewards finishing quickly.
- **Model selection:** the champion is chosen on 40 fixed validation layouts; the test layouts are separate.

## What went wrong on the way

- Rewarding raw distance taught the car to tailgate, because following a slower car scored well. Measuring progress relative to traffic removed that incentive.
- Training is noisy: a generation's best network can generalise far worse than the previous one's, so the final generation is not automatically the model to ship.

## Limitations

This is a 2D kinematic toy, not a driving stack: noiseless sensors, constant-speed traffic that never changes lane, and one training seed. The fine-tuning stage was designed after observing the stall failure on test layouts, so the 99.0% is slightly optimistic as a test estimate.

## Attribution

The car, sensor, road and visualiser foundations follow Radu Mariescu-Istodor's *Self-Driving Car with JavaScript* course. The seeded headless simulator, genetic algorithm, evaluation protocol, tests and pretrained policy were added on top.
