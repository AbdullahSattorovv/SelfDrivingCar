/* Loads the browser scripts, in the order index.html lists them, into a bare JS context. */
const fs = require("node:fs");
const path = require("node:path");

const root = path.join(__dirname, "..");

function loadSimulation() {
    const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
    const files = [...html.matchAll(/<script src="(src\/[^"]+)"/g)].map((m) => m[1]);
    const source = files
        .filter((file) => !file.endsWith("main.js"))
        .map((file) => fs.readFileSync(path.join(root, file), "utf8"))
        .join("\n;\n");
    const exported = "SIM, createRng, createRoad, createTraffic, Episode, NeuralNetwork, nextGeneration, getIntersection, polysIntersect, lerp, medianOfFrames";
    return new Function(`${source}\nreturn { ${exported} };`)();
}

module.exports = { loadSimulation, root };
