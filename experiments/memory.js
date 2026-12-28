/* Does temporal memory help a policy cope with faulty sensors?
 *   node experiments/memory.js run <memoryless|stacked> <seed>   train one policy, then test it
 *   node experiments/memory.js filter                               median filter on the shipped policy
 *   node experiments/memory.js filter-trained                       median filter on trained policies (run after seeds 1-3)
 *   node experiments/memory.js report                            summarise all saved runs
 * Both arms get the same warm start, fault distribution, population and generation budget. */
const fs = require("node:fs");
const path = require("node:path");
const { sim, addSensorFaults, addMedianFilter, evaluate } = require("./lib");

const root = path.join(__dirname, "..");
const out = path.join(__dirname, "results");
const FRAMES = { memoryless: 1, stacked: 3 };
const CONDITIONS = { clean: {}, "noise 0.05": { noise: 0.05 }, "noise 0.10": { noise: 0.1 }, "dropout 10%": { dropout: 0.1 } };
const TEST_SEED = 3000000; // never used for training or selection
const base = JSON.parse(fs.readFileSync(path.join(root, "models", "brain.json"), "utf8"));

/* Widens the input layer to `frames` ray frames. Older frames start with zero weight,
 * so the widened policy initially behaves exactly like the original. */
function widen(brain, frames) {
    const [first, ...rest] = brain.levels;
    const rays = first.weights.slice(0, 7);
    const zeros = Array.from({ length: 7 * (frames - 1) }, () => new Array(brain.sizes[1]).fill(0));
    return {
        sizes: [7 * frames + 2, ...brain.sizes.slice(1)],
        levels: [{ biases: first.biases, weights: [...rays, ...zeros, ...first.weights.slice(7)] }, ...rest],
    };
}

function train(frames, seed, generations = 30, population = 40, layouts = 6) {
    const rng = sim.createRng(1000 + seed);
    const start = widen(base, frames);
    const score = (brain) => {
        const a = evaluate(brain, 500000, 60), b = evaluate(brain, 500000, 60, { noise: 0.08, dropout: 0.05 });
        return a.success + b.success + (a.passed + b.passed) / 4;
    };
    let brains = [start];
    while (brains.length < population) {
        brains.push(sim.nextGeneration([start, start], [1, 0], rng, { elites: 0, tournament: 1, rate: 0.2, sigma: 0.2 })[0]);
    }
    let champion = start, championScore = score(start); // training must beat the warm start to replace it
    for (let g = 0; g < generations; g++) {
        const fitness = new Array(population).fill(0);
        for (let s = 0; s < layouts; s++) {
            const layout = 40000 + seed * 1000 + g * layouts + s;
            const faults = s ? { noise: 0.12 * rng(), dropout: 0.1 * rng() } : undefined;
            const episode = new sim.Episode(brains, layout);
            episode.cars.forEach((car) => addSensorFaults(car, layout, faults));
            while (!episode.finished) episode.step();
            episode.cars.forEach((car, i) => (fitness[i] += episode.fitness(car)));
        }
        const leader = brains[fitness.indexOf(Math.max(...fitness))];
        const value = score(leader);
        if (value > championScore) [champion, championScore] = [leader, value];
        brains = sim.nextGeneration(brains, fitness, rng, { elites: 6, rate: 0.1, sigma: 0.15 });
    }
    return champion;
}

const test = (brain, prepare) => Object.fromEntries(Object.entries(CONDITIONS)
    .map(([name, faults]) => [name, evaluate(brain, TEST_SEED, 500, faults, prepare).success]));

function report() {
    const runs = fs.readdirSync(out).filter((f) => f.endsWith(".json")).map((f) => JSON.parse(fs.readFileSync(path.join(out, f), "utf8")));
    const arms = [...new Set(runs.map((r) => r.arm))];
    console.log(`| Method | Seeds | ${Object.keys(CONDITIONS).join(" | ")} |\n|---|---|${"---|".repeat(4)}`);
    for (const arm of arms) {
        const rows = runs.filter((r) => r.arm === arm);
        const cells = Object.keys(CONDITIONS).map((c) => {
            const v = rows.map((r) => 100 * r.success[c]);
            const mean = v.reduce((a, b) => a + b, 0) / v.length;
            const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, v.length - 1));
            return v.length > 1 ? `${mean.toFixed(1)} ± ${sd.toFixed(1)}` : mean.toFixed(1);
        });
        console.log(`| ${arm} | ${rows.length} | ${cells.join(" | ")} |`);
    }
}

const [command, arm, seed] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });
const save = (name, data) => fs.writeFileSync(path.join(out, `${name}.json`), JSON.stringify(data) + "\n");
if (command === "run") {
    const brain = train(FRAMES[arm], Number(seed));
    save(`${arm}-${seed}`, { arm, seed: Number(seed), success: test(brain), brain });
} else if (command === "filter") {
    const load = (f) => JSON.parse(fs.readFileSync(path.join(root, "models", f), "utf8"));
    save("zz-clean", { arm: "clean-trained", success: test(load("brain.json")) });
    save("zz-clean-median", { arm: "clean-trained + median filter", success: test(load("brain.json"), addMedianFilter) });
} else if (command === "filter-trained") {
    const robust = JSON.parse(fs.readFileSync(path.join(root, "models", "brain.robust.json"), "utf8"));
    save("zz-robust", { arm: "fault-trained (earlier)", success: test(robust) });
    save("zz-robust-median", { arm: "fault-trained (earlier) + median filter", success: test(robust, addMedianFilter) });
    for (const n of [1, 2, 3]) {
        const { brain } = JSON.parse(fs.readFileSync(path.join(out, `memoryless-${n}.json`), "utf8"));
        save(`memoryless-median-${n}`, { arm: "memoryless + median filter", success: test(brain, addMedianFilter) });
    }
} else if (command === "report") {
    report();
}

module.exports = { widen };
