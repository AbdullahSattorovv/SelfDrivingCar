/* DOM-free episode logic shared by the browser demo, the trainer and the tests. */
const SIM = {
    roadCenter: 100,
    roadWidth: 180,
    startY: 100,
    rows: 8,
    maxSteps: 3000,
    stallLimit: 150,
    layers: [9, 8, 4],
    trafficSpeed: 1.95, // cruising speed of the other cars after friction
};

/* Seeded PRNG (mulberry32), so every experiment can be repeated. */
function createRng(seed) {
    let a = seed >>> 0;
    return () => {
        a = (a + 0x6d2b79f5) >>> 0;
        let t = a;
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function createRoad() {
    return new Road(SIM.roadCenter, SIM.roadWidth);
}

/* Rows of one or two slower cars; at least one lane is always open. */
function createTraffic(road, seed) {
    const rng = createRng(seed);
    const traffic = [];
    let y = -100;
    for (let row = 0; row < SIM.rows; row++) {
        const lanes = [0, 1, 2];
        lanes.splice(Math.floor(rng() * 3), 1);
        if (rng() < 0.5) lanes.splice(Math.floor(rng() * 2), 1);
        for (const lane of lanes) {
            traffic.push(new Car(road.getLaneCenter(lane), y, 30, 50, "DUMMY", 2));
        }
        y -= 200 + Math.floor(rng() * 80);
    }
    traffic.forEach((car) => car.update(road.borders, []));
    return traffic;
}

class Episode {
    constructor(brains, seed) {
        this.road = createRoad();
        this.traffic = createTraffic(this.road, seed);
        this.cars = brains.map((brain) => {
            const car = new Car(this.road.getLaneCenter(1), SIM.startY, 30, 50, "AI", 3, "#e74c3c");
            car.brain = brain;
            car.bestGain = 0;
            car.stalled = 0;
            car.done = false;
            car.passed = 0;
            return car;
        });
        this.steps = 0;
    }

    step() {
        this.steps++;
        for (const other of this.traffic) other.update(this.road.borders, []);
        for (const car of this.cars) {
            if (car.done) continue;
            const near = this.traffic.filter((t) => Math.abs(t.y - car.y) < 320);
            car.update(this.road.borders, near);
            car.passed = this.traffic.filter((t) => car.y < t.y - t.height).length;
            // Progress relative to traffic: tailgating a slower car earns nothing.
            const gain = SIM.startY - car.y - SIM.trafficSpeed * this.steps;
            if (gain > car.bestGain + 1) {
                car.bestGain = gain;
                car.stalled = 0;
            } else {
                car.stalled++;
            }
            car.done = car.damaged || (car.brain !== null && car.stalled > SIM.stallLimit) || car.passed === this.traffic.length;
        }
    }

    get finished() {
        return this.steps >= SIM.maxSteps || this.cars.every((car) => car.done);
    }

    fitness(car) {
        return car.bestGain + 200 * car.passed - (car.damaged ? 50 : 0);
    }

    succeeded(car) {
        return !car.damaged && car.passed === this.traffic.length;
    }
}
