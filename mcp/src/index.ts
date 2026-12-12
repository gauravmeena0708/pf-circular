import { McpServer } from "@modelcontextprotocol/server";
import { createMcpHandler } from "agents/mcp/server";
import { z } from "zod";
import { searchCirculars, searchInput } from "./circulars";
import onlineClaimsTimeline from "../../data/policy/online-claims.json";

function createServer() {
	const server = new McpServer({
		name: "EPFO Circular Archive",
		version: "1.0.0",
	});

	server.registerTool(
		"search_circulars",
		{
			description:
				"Search EPFO circular titles, reference numbers, and indexed PDF text. Returns original official links and optional excerpts with source pages where available.",
			inputSchema: searchInput,
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async (input) => {
			try {
				const result = await searchCirculars(input);
				return {
					content: [{ type: "text", text: JSON.stringify(result) }],
					structuredContent: result,
				};
			} catch (error) {
				return {
					isError: true,
					content: [
						{
							type: "text",
							text: `Circular search failed. ${error instanceof Error ? error.message : String(error)}`,
						},
					],
				};
			}
		},
	);

	server.registerTool(
		"get_policy_timeline",
		{
			description:
				"Get the curated historical timeline of EPFO online claim filing and verification, with page evidence and links between circulars.",
			inputSchema: z.object({}),
			annotations: { readOnlyHint: true },
		},
		async () => ({
			content: [{ type: "text", text: JSON.stringify(onlineClaimsTimeline) }],
			structuredContent: onlineClaimsTimeline,
		}),
	);

	server.registerTool(
		"add",
		{ inputSchema: z.object({ a: z.number(), b: z.number() }) },
		async ({ a, b }) => ({
			content: [{ type: "text", text: String(a + b) }],
		}),
	);

	server.registerTool(
		"calculate",
		{
			inputSchema: z.object({
				operation: z.enum(["add", "subtract", "multiply", "divide"]),
				a: z.number(),
				b: z.number(),
			}),
		},
		async ({ operation, a, b }) => {
			let result: number;
			switch (operation) {
				case "add":
					result = a + b;
					break;
				case "subtract":
					result = a - b;
					break;
				case "multiply":
					result = a * b;
					break;
				case "divide":
					if (b === 0)
						return {
							content: [
								{
									type: "text",
									text: "Error: Cannot divide by zero",
								},
							],
						};
					result = a / b;
					break;
			}
			return { content: [{ type: "text", text: String(result) }] };
		},
	);

	return server;
}

const handler = createMcpHandler(createServer);

export default {
	fetch(request: Request, env: Env, ctx: ExecutionContext) {
		return handler(request, env, ctx);
	},
} satisfies ExportedHandler<Env>;
