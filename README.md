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

## Robustness study

**Question:** does a policy trained on perfect sensors survive imperfect ones?

500 layouts (seeds 2000000+), used in neither training nor model selection:

| Policy | Sensors | Success % (95% CI) | Collision % | Traffic passed % |
|---|---|---|---|---|
| Rule-based | clean | 0.8 (0.3–2.0) | 0.0 | 10.5 |
| Rule-based | noise 0.05 | 0.8 (0.3–2.0) | 71.0 | 10.5 |
| Rule-based | noise 0.10 | 0.8 (0.3–2.0) | 98.2 | 10.5 |
| Rule-based | dropout 10% | 0.8 (0.3–2.0) | 69.0 | 10.5 |
| Shipped (clean-trained) | clean | 98.0 (96.4–98.9) | 2.0 | 99.1 |
| Shipped (clean-trained) | noise 0.05 | 36.6 (32.5–40.9) | 63.4 | 56.3 |
| Shipped (clean-trained) | noise 0.10 | 14.2 (11.4–17.5) | 85.8 | 35.2 |
| Shipped (clean-trained) | dropout 10% | 6.8 (4.9–9.4) | 93.2 | 25.8 |
| Fault-trained | clean | 93.4 (90.9–95.3) | 0.0 | 97.1 |
| Fault-trained | noise 0.05 | 85.2 (81.8–88.0) | 2.0 | 90.8 |
| Fault-trained | noise 0.10 | 31.0 (27.1–35.2) | 6.6 | 51.7 |
| Fault-trained | dropout 10% | 23.4 (19.9–27.3) | 27.2 | 44.9 |

**Findings**

- The clean-trained policy is brittle: at noise 0.05 success falls from 98.0% to 36.6%.
- Training with random noise and dropout raises that to 85.2%, at the cost of clean success (98.0% → 93.4%).
- Neither policy is reliable at noise 0.10 or 10% dropout. A memoryless network cannot filter a bad reading over time; frame stacking or a recurrent policy is the next hypothesis to test.
- The rule-based controller (constants tuned by random search) rarely clears the traffic. It is a modest baseline, not the best possible heuristic.

The intervals cover variation across traffic layouts only, not across training seeds: each learned policy comes from a single training run. Reproduce with `npm run benchmark`; `npm run robustify` retrains the fault-trained policy (it stops after 100 generations or 4 minutes, so slower machines may get a different model).

## Features

- Watch the trained driver, train a new population live, or drive yourself (arrows or WASD).
- Inject sensor noise and ray dropout live, and switch between the clean and fault-trained drivers.
- Replay the same traffic, toggle sensors, and save or load a driver as JSON.
- Run outcomes, a training progress chart and a labelled live network view.

## Run it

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
