/* Sealed-test benchmark with 95% Wilson intervals: node experiments/benchmark.js */
const fs = require("node:fs");
const path = require("node:path");
const { ruleBased, evaluate } = require("./lib");
const load = (name) => JSON.parse(fs.readFileSync(path.join(__dirname, "..", "models", name), "utf8"));

const policies = { "Rule-based": ruleBased, "Shipped (clean-trained)": load("brain.json"), "Fault-trained": load("brain.robust.json") };
const conditions = { clean: {}, "noise 0.05": { noise: 0.05 }, "noise 0.10": { noise: 0.1 }, "dropout 10%": { dropout: 0.1 } };
const pct = (x) => (100 * x).toFixed(1);

console.log("| Policy | Sensors | Success % (95% CI) | Collision % | Traffic passed % |\n|---|---|---|---|---|");
for (const [name, policy] of Object.entries(policies)) {
    for (const [condition, faults] of Object.entries(conditions)) {
        const r = evaluate(policy, 2000000, 500, faults);
        console.log(`| ${name} | ${condition} | ${pct(r.success)} (${r.successCI.map(pct).join("–")}) | ${pct(r.collision)} | ${pct(r.passed)} |`);
    }
}
