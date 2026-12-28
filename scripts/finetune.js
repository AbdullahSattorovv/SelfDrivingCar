/* Deterministic fine-tuning of models/brain.base.json with hard-layout mining: npm run finetune
 * Training seeds start at 10000, validation at 500000. Test seeds (900000+) are never touched. */
const fs = require("node:fs");
const path = require("node:path");
const { loadSimulation, root } = require("./load");
const { evaluate } = require("./evaluate");

const sim = loadSimulation();
const POPULATION = 60;
const FRESH_LAYOUTS = 8;
const GENERATIONS = 7;

const start = JSON.parse(fs.readFileSync(path.join(root, "models", "brain.base.json"), "utf8"));
const rng = sim.createRng(11);
let brains = [start];
while (brains.length < POPULATION) {
    brains.push(sim.nextGeneration([start, start], [1, 0], rng, { elites: 0, tournament: 1, rate: 0.2, sigma: 0.3 })[0]);
}

const run = (population, seed) => {
    const episode = new sim.Episode(population, seed);
    while (!episode.finished) episode.step();
    return episode;
};
/* Reward finishing, then finishing quickly; punish collisions. */
const score = (episode, car) =>
    (episode.succeeded(car) ? 1000 - episode.steps / 10 : 0) +
    (1000 * car.passed) / episode.traffic.length -
    (car.damaged ? 500 : 0);

let champion = start;
let championScore = -Infinity;
const hard = [];

for (let g = 0; g < GENERATIONS; g++) {
    const seeds = Array.from({ length: FRESH_LAYOUTS }, (_, s) => 10000 + g * FRESH_LAYOUTS + s);
    seeds.push(...hard.slice(-6)); // revisit layouts that recent leaders failed
    const fitness = new Array(POPULATION).fill(0);
    for (const seed of seeds) {
        const episode = run(brains, seed);
        episode.cars.forEach((car, i) => (fitness[i] += score(episode, car)));
    }
    const leader = brains[fitness.indexOf(Math.max(...fitness))];
    for (const seed of seeds) {
        const episode = run([leader], seed);
        if (!episode.succeeded(episode.cars[0]) && !hard.includes(seed)) hard.push(seed);
    }
    const v = evaluate(sim, leader, 500000, 200);
    console.log(`gen ${g}  validation success ${(100 * v.successRate).toFixed(1)}%  collision ${(100 * v.collisionRate).toFixed(1)}%`);
    if (v.successRate - v.collisionRate > championScore) {
        championScore = v.successRate - v.collisionRate;
        champion = leader;
    }
    brains = sim.nextGeneration(brains, fitness, rng, {
        elites: 4, tournament: 4, rate: 0.1, sigma: 0.35 * Math.max(0.3, 1 - g / 150),
    });
}

const json = JSON.stringify(champion);
fs.writeFileSync(path.join(root, "models", "brain.json"), json + "\n");
fs.writeFileSync(path.join(root, "models", "brain.js"), `const PRETRAINED_BRAIN = ${json};\n`);
