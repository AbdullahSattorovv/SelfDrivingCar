const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { loadSimulation, root } = require("../scripts/load");
const { evaluate } = require("../scripts/evaluate");

const sim = loadSimulation();
const brain = () => JSON.parse(fs.readFileSync(path.join(root, "models", "brain.json"), "utf8"));

test("index.html scripts load in order and every referenced file exists", () => {
    const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
    for (const [, file] of html.matchAll(/(?:src|href)="([^"#:]+)"/g)) {
        assert.ok(fs.existsSync(path.join(root, file)), file);
    }
    assert.equal(typeof sim.Episode, "function");
});

test("geometry: segment and polygon intersection", () => {
    const hit = sim.getIntersection({ x: 0, y: 0 }, { x: 10, y: 10 }, { x: 0, y: 10 }, { x: 10, y: 0 });
    assert.equal(hit.offset, 0.5);
    const square = (o) => [{ x: o, y: o }, { x: o + 10, y: o }, { x: o + 10, y: o + 10 }, { x: o, y: o + 10 }];
    assert.equal(sim.polysIntersect(square(0), square(5)), true);
    assert.equal(sim.polysIntersect(square(0), square(20)), false);
});

test("traffic is deterministic per seed and always leaves an open lane", () => {
    const positions = (seed) => sim.createTraffic(sim.createRoad(), seed).map((c) => [c.x, c.y]);
    assert.deepEqual(positions(1), positions(1));
    assert.notDeepEqual(positions(1), positions(2));
    const rows = {};
    for (const [, y] of positions(3)) rows[y] = (rows[y] || 0) + 1;
    assert.ok(Object.values(rows).every((n) => n <= 2));
});

test("evolution keeps the population size and the elite", () => {
    const rng = sim.createRng(1);
    const brains = Array.from({ length: 10 }, () => sim.NeuralNetwork.create(sim.SIM.layers, rng));
    const next = sim.nextGeneration(brains, brains.map((_, i) => i), rng);
    assert.equal(next.length, 10);
    assert.equal(next[0], brains[9]);
});

test("a stationary car ends the episode", () => {
    const idle = sim.NeuralNetwork.create(sim.SIM.layers, () => 0.5);
    const episode = new sim.Episode([idle], 1);
    while (!episode.finished) episode.step();
    assert.ok(episode.steps <= sim.SIM.stallLimit + 1);
});

test("Wilson interval stays inside [0, 1] and brackets the estimate", () => {
    const { wilson } = require("../experiments/lib");
    for (const k of [0, 50, 100]) {
        const [lo, hi] = wilson(k, 100);
        assert.ok(lo >= 0 && hi <= 1 && lo <= k / 100 + 1e-12 && hi >= k / 100 - 1e-12);
    }
});

test("sensor faults are reproducible and degrade the clean-trained policy", () => {
    const lab = require("../experiments/lib");
    const faults = { noise: 0.1, dropout: 0.1 };
    const run = () => lab.evaluate(brain(), 900000, 40, faults);
    assert.deepEqual(run(), run());
    assert.ok(run().success < lab.evaluate(brain(), 900000, 40).success);
});

test("the shipped policy still drives on held-out traffic", () => {
    assert.ok(evaluate(sim, brain(), 900000, 50).successRate >= 0.9);
});

test("a three-frame median removes a one-frame sensor glitch", () => {
    assert.deepEqual(sim.medianOfFrames([[0.5, 0.2], [0, 0.9], [0.5, 0.2]]), [0.5, 0.2]);
});

test("widening the input for frame stacking does not change behaviour", () => {
    const { widen } = require("../experiments/memory");
    const run = (b) => evaluate(sim, b, 900000, 20);
    assert.deepEqual(run(widen(brain(), 3)), run(brain()));
});
