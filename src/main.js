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
const POPULATION = 100;

let mode, brains, episode, generation, paused = false;

function start(newMode) {
    mode = newMode;
    generation = 1;
    brains = mode === "demo"
        ? [PRETRAINED_BRAIN]
        : Array.from({ length: POPULATION }, () => NeuralNetwork.create(SIM.layers));
    newEpisode();
}

function newEpisode() {
    episode = new Episode(brains, Math.floor(Math.random() * 1e9));
}

function advance() {
    episode.step();
    if (!episode.finished) return;
    if (mode === "train") {
        brains = nextGeneration(brains, episode.cars.map((car) => episode.fitness(car)), Math.random);
    }
    generation++;
    newEpisode();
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

    el("mode").textContent = mode === "demo" ? "pretrained" : "training";
    el("generation").textContent = generation;
    el("alive").textContent = alive.length;
    el("passed").textContent = `${leader.passed} / ${episode.traffic.length}`;

    carCanvas.height = window.innerHeight;
    networkCanvas.height = window.innerHeight;
    carCtx.translate(0, -leader.y + carCanvas.height * 0.7);
    episode.road.draw(carCtx);
    episode.traffic.forEach((car) => car.draw(carCtx, sprite));
    carCtx.globalAlpha = 0.2;
    episode.cars.forEach((car) => car.draw(carCtx, sprite));
    carCtx.globalAlpha = 1;
    leader.draw(carCtx, null, true); // solid colour, so your car stands out from traffic
    Visualizer.drawNetwork(networkCtx, leader.brain, leader.layers);
    requestAnimationFrame(animate);
}

el("demoBtn").addEventListener("click", () => start("demo"));
el("trainBtn").addEventListener("click", () => start("train"));
el("pauseBtn").addEventListener("click", () => {
    paused = !paused;
    el("pauseBtn").textContent = paused ? "Resume" : "Pause";
});

start("demo");
requestAnimationFrame(animate);
