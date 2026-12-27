/* Headless training: node scripts/train.js [--generations N] [--population N] [--seed N] [--budget seconds]
 * Delete models/checkpoint.json to start from scratch. */
const fs = require("node:fs");
const path = require("node:path");
const { loadSimulation, root } = require("./load");
const { evaluate } = require("./evaluate");

const sim = loadSimulation();
const arg = (name, fallback) => {
    const i = process.argv.indexOf(`--${name}`);
    return i > 0 ? Number(process.argv[i + 1]) : fallback;
};
const generations = arg("generations", 200);
const population = arg("population", 100);
const seed = arg("seed", 7);
const scenarios = arg("scenarios", 3);

const checkpoint = path.join(root, "models", "checkpoint.json");
const budget = arg("budget", Infinity); // seconds; rerun the same command to resume
const started = Date.now();

const rng = sim.createRng(seed);
let brains = Array.from({ length: population }, () => sim.NeuralNetwork.create(sim.SIM.layers, rng));
let champion = null;
let championScore = -Infinity;

let first = 0;
if (fs.existsSync(checkpoint)) {
    ({ first, brains, champion, championScore } = JSON.parse(fs.readFileSync(checkpoint, "utf8")));
}

for (let g = first; g < generations; g++) {
    const fitness = new Array(population).fill(0);
    for (let s = 0; s < scenarios; s++) {
        const episode = new sim.Episode(brains, 1000 + g * scenarios + s); // fresh training traffic
        while (!episode.finished) episode.step();
        episode.cars.forEach((car, i) => (fitness[i] += episode.fitness(car) / scenarios));
    }
    const best = fitness.indexOf(Math.max(...fitness));
    // Choose the champion on a fixed validation set, never on the test set.
    const validation = evaluate(sim, brains[best], 500000, 40);
    const score = validation.successRate * 1000 + validation.meanPassed;
    if (score > championScore) {
        championScore = score;
        champion = brains[best];
    }
    if (g % 5 === 0 || g === generations - 1) {
        console.log(`gen ${g}  train fitness ${fitness[best].toFixed(0)}  validation success ${(validation.successRate * 100).toFixed(0)}%`);
    }
    // One RNG per generation, so a resumed run matches an uninterrupted one.
    brains = sim.nextGeneration(brains, fitness, sim.createRng(seed * 100003 + g));
    fs.writeFileSync(checkpoint, JSON.stringify({ first: g + 1, brains, champion, championScore }));
    if ((Date.now() - started) / 1000 > budget) break;
}

const json = JSON.stringify(champion);
fs.writeFileSync(path.join(root, "models", "brain.json"), json + "\n");
fs.writeFileSync(path.join(root, "models", "brain.js"), `const PRETRAINED_BRAIN = ${json};\n`);
