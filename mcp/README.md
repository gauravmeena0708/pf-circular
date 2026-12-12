# EPFO Circular Archive MCP

The Worker exposes the public EPFO circular archive over streamable HTTP at
[the hosted MCP endpoint](https://mcp.gauravmeena0708.workers.dev/mcp).

`search_circulars` accepts title keywords or a circular number. It returns the
match count and up to 20 results, with official English and Hindi PDF links
where available. Use `financial_year` (for example, `2026-2027`) and
`division` (for example, `Compliance`) to narrow the results. Exact circular
numbers rank first.

Set `include_excerpts` to `true` to include short excerpts from available
extracted text. Each excerpt links to its source PDF. The archive indexes up to
two pages per PDF and uses OCR when needed. The Worker reads published archive
data from GitHub Pages.

Example arguments

```json
{
	"query": "e-office downtime",
	"financial_year": "2026-2027",
	"limit": 3,
	"include_excerpts": true
}
```

Run these commands from this directory for local development and deployment.

```sh
npm ci
npm run type-check
npm run dev
npm run deploy
```

The local MCP endpoint is `http://localhost:8787/mcp`.
