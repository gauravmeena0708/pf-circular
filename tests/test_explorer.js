const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const context = vm.createContext({});
vm.runInContext(fs.readFileSync('explorer-data.js', 'utf8') + '\nthis.data = ExplorerData;', context);
const data = context.data;
const assignments = JSON.parse(fs.readFileSync('data/topics/assignments.json', 'utf8')).rows;
const documents = JSON.parse(fs.readFileSync('data/search/catalog.json', 'utf8')).documents;
const filters = {
    activeTier: 'policy', selectedFY: '2025-2026', selectedDivision: 'HRM', selectedDocType: ''
};

const rows = data.filterRows(assignments, filters);
assert.equal(rows.length, assignments.filter(row =>
    row[4] === '2025-2026' && row[6] === 'policy' && row[7] === 'HRM').length);
assert(rows.length < assignments.filter(row => row[7] === 'HRM').length);
const summary = data.summarize(rows, documents);
assert.equal([...summary.subtopics.values()].reduce((a, b) => a + b, 0), rows.length);
assert.equal(summary.years['2025-2026'].HRM, rows.length);
assert.equal(data.filterRows(assignments, { ...filters, selectedDocType: 'Missing' }).length, 0);
assert.equal(data.summarize([], documents).subtopics.size, 0);

const network = {
    nodes: [],
    links: [{ source: 'a', target: 'b', value: 100, document_ids: [1, 2, 3], example_ids: [1] }]
};
const filtered = data.filterNetwork(network, [[2], [3]]);
assert.equal(filtered.links[0].value, 2);
assert.equal(filtered.links[0].example_ids.join(','), '2,3');
assert.equal(data.filterNetwork(network, []).links.length, 0);
console.log('Explorer filter and count checks passed.');
