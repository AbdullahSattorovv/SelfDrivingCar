/* Held-out evaluation: node scripts/evaluate.js */
const fs = require("node:fs");
const path = require("node:path");
const { loadSimulation, root } = require("./load");

/* Runs one brain on `count` traffic layouts starting at `firstSeed`. */
function evaluate(sim, brain, firstSeed, count) {
    let successes = 0;
    let collisions = 0;
    let passed = 0;
    for (let k = 0; k < count; k++) {
        const episode = new sim.Episode([brain], firstSeed + k);
        while (!episode.finished) episode.step();
        const car = episode.cars[0];
        successes += episode.succeeded(car) ? 1 : 0;
        collisions += car.damaged ? 1 : 0;
        passed += car.passed / episode.traffic.length;
    }
    return { successRate: successes / count, collisionRate: collisions / count, meanPassed: passed / count };
}

module.exports = { evaluate };

if (require.main === module) {
    const sim = loadSimulation();
    const trained = JSON.parse(fs.readFileSync(path.join(root, "models", "brain.json"), "utf8"));
    const rng = sim.createRng(123);
    const show = (name, r) =>
        console.log(`${name.padEnd(22)} success ${(100 * r.successRate).toFixed(1)}%  collision ${(100 * r.collisionRate).toFixed(1)}%  traffic passed ${(100 * r.meanPassed).toFixed(1)}%`);
    show("trained policy", evaluate(sim, trained, 900000, 500));
    // Baseline: untrained networks, one per layout.
    const total = { successRate: 0, collisionRate: 0, meanPassed: 0 };
    for (let k = 0; k < 500; k++) {
        const r = evaluate(sim, sim.NeuralNetwork.create(sim.SIM.layers, rng), 900000 + k, 1);
        for (const key in total) total[key] += r[key] / 500;
    }
    show("untrained baseline", total);
}
