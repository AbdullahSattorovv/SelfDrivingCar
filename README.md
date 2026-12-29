# Self-Driving Car: Neuroevolution from Scratch

A small neural network learns to overtake traffic from ray sensors, speed and heading. Plain JavaScript, no ML libraries.

**[Live demo](https://abdullahsattorovv.github.io/ai-driver/)**

![The pretrained driver overtaking traffic](docs/demo.png)

## Results

500 unseen traffic layouts:

| Policy | Passed all traffic | Collisions |
|---|---|---|
| Fine-tuned (shipped) | 99.0% | 1.0% |
| Base genetic algorithm | 94.8% | 0.0% |
| Untrained | 0.0% | 25.4% |

## Sensor faults

- The clean-trained policy is brittle: success falls from 98.0% to 36.6% at noise 0.05. Training with faults raises this to 85.2%.
- A three-frame median filter, without retraining, raises it to 92.8%.
- Stacking three frames as input showed no advantage with the same training budget.

These studies use separate sets of 500 layouts, so clean scores differ slightly between them. Saved runs are in `experiments/results/`.

## Method

9 inputs → 8 hidden (tanh) → 4 controls, trained by a genetic algorithm (population 100, 200 generations), then fine-tuned.

## Run

Open `index.html`, or:

```bash
npm test
npm run evaluate
npm run benchmark
```

## Limitations

A 2D toy, not a driving stack. The shipped policy comes from one training run, and fine-tuning was designed after seeing test failures, so 99.0% is slightly optimistic.

## Credits

Car, sensor, road and visualiser foundations follow Radu Mariescu-Istodor's *Self-Driving Car with JavaScript* course.
