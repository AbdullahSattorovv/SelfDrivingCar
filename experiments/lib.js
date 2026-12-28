/* Shared experiment utilities: sensor faults, baselines, evaluation with confidence intervals. */
const { loadSimulation } = require("../scripts/load");

const sim = loadSimulation();

/* 95% Wilson score interval for a binomial proportion. */
function wilson(successes, n, z = 1.96) {
    const p = successes / n;
    const denom = 1 + (z * z) / n;
    const center = (p + (z * z) / (2 * n)) / denom;
    const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / denom;
    return [Math.max(0, center - half), Math.min(1, center + half)];
}

/* A hand-written controller using the same observation as the network.
 * Constants were tuned by random search on training layouts (seeds 10000+).
 * Rays are ordered left (0) to right (6). Steers towards the more open side. */
function ruleBased(inputs) {
    const [l3, l2, l1, mid, r1, r2, r3, , heading] = inputs; // closeness: 0 clear, 1 touching
    const left = l1 + 0.102 * l2 + 0.711 * l3;
    const right = r1 + 0.102 * r2 + 0.711 * r3;
    let target = 0; // desired sin(heading); positive turns left
    if (mid > 0.464 || Math.abs(left - right) > 1.035) target = left <= right ? 0.276 : -0.276;
    return [mid < 0.742 ? 1 : 0, heading < target - 0.03 ? 1 : 0, heading > target + 0.03 ? 1 : 0, 0];
}

/* Corrupts one car's ray readings. The car acts on readings taken after each move. */
function addSensorFaults(car, seed, { noise = 0, dropout = 0 } = {}) {
    if (!noise && !dropout) return;
    const rng = sim.createRng(seed ^ 0x5eed);
    const gauss = () => Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
    const sense = car.sensor.update.bind(car.sensor);
    car.sensor.update = (borders, traffic) => {
        sense(borders, traffic);
        car.sensor.readings = car.sensor.readings.map((r) => {
            if (dropout && rng() < dropout) return null;
            if (!noise) return r;
            const closeness = Math.min(1, Math.max(0, (r ? 1 - r.offset : 0) + noise * gauss()));
            return { offset: 1 - closeness };
        });
    };
}

/* Classical baseline: per-ray median of the last three frames. Add after the faults. */
function addMedianFilter(car) {
    const sense = car.sensor.update.bind(car.sensor);
    let history = [];
    car.sensor.update = (borders, traffic) => {
        sense(borders, traffic);
        history = [...history, car.sensor.readings.map((r) => (r ? 1 - r.offset : 0))].slice(-3);
        car.sensor.readings = sim.medianOfFrames(history).map((closeness) => ({ offset: 1 - closeness }));
    };
}

/* Runs one episode. `policy` is a network or a function of the observation. */
function runEpisode(policy, seed, faults, prepare) {
    const isNet = typeof policy !== "function";
    const episode = new sim.Episode([isNet ? policy : null], seed);
    const car = episode.cars[0];
    addSensorFaults(car, seed, faults);
    if (prepare) prepare(car);
    while (!episode.finished) {
        episode.step();
        if (!isNet && !car.damaged) {
            car.sensor.update(episode.road.borders, episode.traffic.filter((t) => Math.abs(t.y - car.y) < 320));
            const inputs = car.sensor.readings.map((r) => (r ? 1 - r.offset : 0));
            inputs.push(car.speed / car.maxSpeed, Math.sin(car.angle));
            const [forward, left, right, reverse] = policy(inputs);
            Object.assign(car.controls, { forward, left, right, reverse });
            // A scripted policy has no network, so apply the same stall rule here.
            if (car.stalled > sim.SIM.stallLimit) car.done = true;
        }
    }
    return {
        success: episode.succeeded(car),
        collision: car.damaged,
        passed: car.passed / episode.traffic.length,
        steps: episode.steps,
    };
}

function evaluate(policy, firstSeed, count, faults, prepare) {
    let successes = 0, collisions = 0, passed = 0;
    for (let k = 0; k < count; k++) {
        const r = runEpisode(policy, firstSeed + k, faults, prepare);
        successes += r.success;
        collisions += r.collision;
        passed += r.passed;
    }
    return {
        episodes: count,
        success: successes / count,
        successCI: wilson(successes, count),
        collision: collisions / count,
        collisionCI: wilson(collisions, count),
        passed: passed / count,
    };
}

module.exports = { sim, wilson, ruleBased, addSensorFaults, addMedianFilter, runEpisode, evaluate };
