/* Small feed-forward policy: tanh hidden layers, thresholded outputs. */
class NeuralNetwork {
    static create(sizes, rng = Math.random) {
        const levels = [];
        for (let l = 0; l < sizes.length - 1; l++) {
            levels.push({
                weights: Array.from({ length: sizes[l] }, () =>
                    Array.from({ length: sizes[l + 1] }, () => rng() * 2 - 1)),
                biases: Array.from({ length: sizes[l + 1] }, () => rng() * 2 - 1),
            });
        }
        return { sizes: [...sizes], levels };
    }

    /* Returns the activations of every layer, inputs first. */
    static activations(inputs, net) {
        const layers = [inputs];
        net.levels.forEach((level, l) => {
            const prev = layers[l];
            const last = l === net.levels.length - 1;
            layers.push(level.biases.map((bias, j) => {
                let sum = bias;
                for (let i = 0; i < prev.length; i++) sum += prev[i] * level.weights[i][j];
                return last ? (sum > 0 ? 1 : 0) : Math.tanh(sum);
            }));
        });
        return layers;
    }

    static feedForward(inputs, net) {
        const layers = NeuralNetwork.activations(inputs, net);
        return layers[layers.length - 1];
    }
}
