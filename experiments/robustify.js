/* Fine-tunes the base policy under random sensor faults (domain randomisation): node experiments/robustify.js */
const fs = require("node:fs");
const path = require("node:path");
const { sim, addSensorFaults, evaluate } = require("./lib");
const root = path.join(__dirname, "..");

const start = JSON.parse(fs.readFileSync(path.join(root, "models", "brain.base.json"), "utf8"));
const rng = sim.createRng(21);
let brains = [start];
while (brains.length < 48) {
    brains.push(sim.nextGeneration([start, start], [1, 0], rng, { elites: 0, tournament: 1, rate: 0.3, sigma: 0.4 })[0]);
}
let champion = start, championScore = -Infinity;
const started = Date.now();
for (let g = 0; g < 100 && Date.now() - started < 240000; g++) {
    const fitness = new Array(brains.length).fill(0);
    for (let s = 0; s < 3; s++) {
        const layout = 20000 + g * 3 + s;
        const faults = s ? { noise: 0.15 * rng(), dropout: 0.15 * rng() } : undefined;
        const episode = new sim.Episode(brains, layout);
        episode.cars.forEach((car) => addSensorFaults(car, layout, faults));
        while (!episode.finished) episode.step();
        episode.cars.forEach((car, i) => (fitness[i] += episode.fitness(car)));
    }
    if (g % 3 === 2) {
        const leader = brains[fitness.indexOf(Math.max(...fitness))];
        const a = evaluate(leader, 500000, 40), b = evaluate(leader, 500000, 40, { noise: 0.1, dropout: 0.1 });
        const score = a.success + b.success + (a.passed + b.passed) / 4;
        if (score > championScore) {
            [champion, championScore] = [leader, score];
            fs.writeFileSync(path.join(root, "models", "brain.robust.json"), JSON.stringify(champion) + "\n");
            console.log(`gen ${g}  validation clean ${a.success.toFixed(2)}  faulty ${b.success.toFixed(2)}`);
        }
    }
    brains = sim.nextGeneration(brains, fitness, rng, { sigma: 0.3 });
}
