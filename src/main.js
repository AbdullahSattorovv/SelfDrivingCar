/* Browser UI: runs a pretrained demo or live evolution. */
const carCanvas = document.getElementById("carCanvas");
const networkCanvas = document.getElementById("networkCanvas");
const carCtx = carCanvas.getContext("2d");
const networkCtx = networkCanvas.getContext("2d");
carCanvas.width = 200;
networkCanvas.width = 300;

const el = (id) => document.getElementById(id);
const sprite = new Image();
sprite.src = "assets/car.png";

let driver = PRETRAINED_BRAIN, seed = 0, tally, history = [], leaderBrain = driver;
const keys = {};
const KEYS = { ArrowUp: "forward", KeyW: "forward", ArrowDown: "reverse", KeyS: "reverse",
    ArrowLeft: "left", KeyA: "left", ArrowRight: "right", KeyD: "right" };
const POPULATION = 100;

let mode, brains, episode, generation, paused = false;

function start(newMode) {
    mode = newMode;
    generation = 1;
    tally = { runs: 0, passed: 0, crashed: 0, stuck: 0 };
    history = [];
    brains = mode === "demo" ? [driver]
        : mode === "drive" ? [null]
        : Array.from({ length: POPULATION }, () => NeuralNetwork.create(SIM.layers));
    newEpisode();
}

function newEpisode(nextSeed = Math.floor(Math.random() * 1e9)) {
    seed = nextSeed;
    episode = new Episode(brains, seed);
    episode.cars.forEach(addLiveFaults);
}

/* Applies the sliders, then the optional median filter, to every new set of ray readings. */
function addLiveFaults(car) {
    const sense = car.sensor.update.bind(car.sensor);
    let history = [];
    car.sensor.update = (borders, traffic) => {
        sense(borders, traffic);
        const noise = Number(el("noise").value), dropout = Number(el("dropout").value);
        const closenessOf = (r) => (r ? 1 - r.offset : 0);
        car.truth = car.sensor.readings.map(closenessOf);
        let seen = car.truth.map((value) => {
            if (Math.random() < dropout) return 0;
            if (!noise) return value;
            const gauss = Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
            return Math.min(1, Math.max(0, value + noise * gauss));
        });
        history = [...history, seen].slice(-3);
        if (el("median").checked) seen = medianOfFrames(history);
        car.seen = seen;
        // x and y let the sensor overlay draw where each reading lands.
        car.sensor.readings = seen.map((value, i) => {
            if (value === 0) return null;
            const [from, to] = car.sensor.rays[i];
            return { offset: 1 - value, x: lerp(from.x, to.x, 1 - value), y: lerp(from.y, to.y, 1 - value) };
        });
    };
}

/* Top-down view of the rays: where obstacles are, and where the policy believes they are. */
function drawScope(car) {
    const ctx = el("scopeCanvas").getContext("2d");
    const { width, height } = ctx.canvas;
    const cx = width / 2, cy = height - 12, radius = height - 24;
    ctx.clearRect(0, 0, width, height);
    if (!car.truth) return;
    const count = car.truth.length, spread = car.sensor.raySpread;
    const point = (i, distance) => {
        const angle = lerp(spread / 2, -spread / 2, i / (count - 1));
        return [cx - Math.sin(angle) * radius * distance, cy - Math.cos(angle) * radius * distance];
    };
    for (let i = 0; i < count; i++) {
        ctx.strokeStyle = "#3b414b";
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(...point(i, 1));
        ctx.stroke();
        ctx.strokeStyle = "#7fd4e0";
        ctx.beginPath();
        ctx.arc(...point(i, 1 - car.truth[i]), 5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "#f4b740";
        ctx.beginPath();
        ctx.arc(...point(i, 1 - car.seen[i]), 3, 0, Math.PI * 2);
        ctx.fill();
    }
    ctx.fillStyle = "#eeede8";
    ctx.fillRect(cx - 4, cy - 6, 8, 12);
}

function advance() {
    if (mode === "drive") {
        const car = episode.cars[0];
        for (const name of ["forward", "left", "right", "reverse"]) car.controls[name] = Boolean(keys[name]);
        const moving = episode.steps > 0 || Object.values(keys).some(Boolean);
        if (!moving) return car.sensor.update(episode.road.borders, episode.traffic);
        episode.step();
        if (!car.damaged) car.sensor.update(episode.road.borders, episode.traffic);
    } else {
        episode.step();
    }
    if (!episode.finished) return;

    const best = episode.cars.reduce((a, b) => (episode.fitness(b) > episode.fitness(a) ? b : a));
    tally.runs++;
    if (episode.succeeded(best)) tally.passed++;
    else if (best.damaged) tally.crashed++;
    else tally.stuck++;
    if (mode === "train") {
        history.push(Math.max(...episode.cars.map((car) => car.passed)) / episode.traffic.length);
        leaderBrain = best.brain;
        brains = nextGeneration(brains, episode.cars.map((car) => episode.fitness(car)), Math.random);
    }
    generation++;
    newEpisode();
}

function drawChart() {
    const ctx = el("chartCanvas").getContext("2d");
    const { width, height } = ctx.canvas;
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "#f4b740";
    ctx.lineWidth = 2;
    ctx.beginPath();
    history.forEach((value, i) => {
        const x = (i / Math.max(history.length - 1, 1)) * (width - 4) + 2;
        const y = height - 2 - value * (height - 4);
        if (i) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
    });
    ctx.stroke();
}

function drawInputLabels() {
    const names = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "spd", "hdg"];
    networkCtx.fillStyle = "#f1f2f6";
    networkCtx.font = "11px system-ui";
    networkCtx.textAlign = "center";
    names.forEach((name, i) => networkCtx.fillText(name,
        lerp(50, networkCanvas.width - 50, i / (names.length - 1)), networkCanvas.height - 22));
}

const STEP_MS = 1000 / 60;
let previous = null, pending = 0;

function animate(now) {
    // Fixed timestep: the same driving speed on 60 Hz and 144 Hz screens.
    pending += previous === null ? STEP_MS : Math.min(now - previous, 100);
    previous = now;
    for (; pending >= STEP_MS; pending -= STEP_MS) {
        if (paused) continue;
        for (let i = 0; i < Number(el("speed").value); i++) advance();
    }
    const alive = episode.cars.filter((car) => !car.done);
    const pool = alive.length ? alive : episode.cars;
    const leader = pool.reduce((a, b) => (episode.fitness(b) > episode.fitness(a) ? b : a));

    el("mode").textContent = { demo: "AI driving", train: "training", drive: "you (arrows or WASD)" }[mode];
    el("stats").textContent = `Runs ${tally.runs}: ${tally.passed} cleared, ${tally.crashed} crashed, ${tally.stuck} stuck or timed out`;
    drawChart();
    el("generation").textContent = generation;
    el("alive").textContent = alive.length;
    el("passed").textContent = `${leader.passed} / ${episode.traffic.length}`;

    carCanvas.height = carCanvas.clientHeight;
    networkCanvas.height = 290;
    drawScope(leader);
    carCtx.translate(0, -leader.y + carCanvas.height * 0.7);
    episode.road.draw(carCtx);
    episode.traffic.forEach((car) => car.draw(carCtx, sprite));
    carCtx.globalAlpha = 0.2;
    if (mode === "train") episode.cars.forEach((car) => car.draw(carCtx, sprite));
    carCtx.globalAlpha = 1;
    leader.draw(carCtx, sprite, el("sensors").checked);
    // While you drive, the network still reads your sensors and shows what the AI would press.
    let { brain, layers } = leader;
    if (mode === "drive") {
        brain = driver;
        const inputs = leader.sensor.readings.map((r) => (r == null ? 0 : 1 - r.offset));
        while (inputs.length < SIM.layers[0] - 2) inputs.push(0);
        inputs.push(leader.speed / leader.maxSpeed, Math.sin(leader.angle));
        layers = NeuralNetwork.activations(inputs, brain);
    }
    Visualizer.drawNetwork(networkCtx, brain, layers);
    drawInputLabels();
    if (mode === "drive") {
        networkCtx.fillText("AI suggestion for your position", networkCanvas.width / 2, 16);
    }
    requestAnimationFrame(animate);
}

for (const id of ["noise", "dropout"]) {
    el(id).addEventListener("input", () => (el(`${id}Out`).textContent = Number(el(id).value).toFixed(2)));
}
el("driverSelect").addEventListener("change", (event) => {
    driver = event.target.value === "robust" ? ROBUST_BRAIN : PRETRAINED_BRAIN;
    start("demo");
});
el("demoBtn").addEventListener("click", () => start("demo"));
el("trainBtn").addEventListener("click", () => start("train"));
el("pauseBtn").addEventListener("click", () => {
    paused = !paused;
    el("pauseBtn").textContent = paused ? "Resume" : "Pause";
});

el("driveBtn").addEventListener("click", () => start("drive"));
el("replayBtn").addEventListener("click", () => newEpisode(seed));
for (const [type, down] of [["keydown", true], ["keyup", false]]) {
    addEventListener(type, (event) => {
        if (mode !== "drive" || !KEYS[event.code]) return;
        event.preventDefault();
        keys[KEYS[event.code]] = down;
    });
}
el("saveBtn").addEventListener("click", () => {
    const brain = mode === "train" ? leaderBrain : driver;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(brain)], { type: "application/json" }));
    link.download = "driver.json";
    link.click();
    URL.revokeObjectURL(link.href);
});
el("loadInput").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    try {
        const brain = JSON.parse(await file.text());
        const probe = NeuralNetwork.feedForward(new Array(SIM.layers[0]).fill(0), brain);
        if (String(brain.sizes) !== String(SIM.layers) || probe.length !== 4) throw new Error("shape");
        driver = brain;
        start("demo");
    } catch {
        el("stats").textContent = "That file is not a driver saved by this page.";
        alert("Could not load: choose a driver.json saved by this page.");
    }
    event.target.value = "";
});

start("demo");
requestAnimationFrame(animate);
