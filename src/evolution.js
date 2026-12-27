/* Genetic algorithm: elitism, tournament selection, uniform crossover, Gaussian mutation. */
function gaussian(rng) {
    return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}

function breed(a, b, rng, rate, sigma) {
    const gene = (x, y) => {
        const value = rng() < 0.5 ? x : y;
        return rng() < rate ? value + gaussian(rng) * sigma : value;
    };
    return {
        sizes: [...a.sizes],
        levels: a.levels.map((level, l) => ({
            weights: level.weights.map((row, i) => row.map((w, j) => gene(w, b.levels[l].weights[i][j]))),
            biases: level.biases.map((v, j) => gene(v, b.levels[l].biases[j])),
        })),
    };
}

function nextGeneration(brains, fitness, rng, { elites = 4, tournament = 5, rate = 0.1, sigma = 0.5 } = {}) {
    const ranked = brains.map((_, i) => i).sort((a, b) => fitness[b] - fitness[a]);
    const pick = () => {
        let best = brains.length - 1;
        for (let k = 0; k < tournament; k++) best = Math.min(best, Math.floor(rng() * brains.length));
        return brains[ranked[best]];
    };
    const next = ranked.slice(0, elites).map((i) => brains[i]);
    while (next.length < brains.length) next.push(breed(pick(), pick(), rng, rate, sigma));
    return next;
}
