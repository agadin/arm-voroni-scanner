/**
 * Cloudflare Worker + Container Durable Object for the arm-cast pipeline.
 *
 * Routes:
 *   POST /process  → proxy to container (with API key auth)
 *   GET  /health   → proxy to container
 *   *              → 404
 */

import { DurableObject } from "cloudflare:workers";

interface Env {
	MESH_PROCESSOR: DurableObjectNamespace;
	API_KEY: string;
	ALLOWED_ORIGIN: string; // e.g. "https://your-site.com"
}

// ---------------------------------------------------------------------------
// Container Durable Object
// ---------------------------------------------------------------------------
export class MeshProcessor extends DurableObject<Env> {
	container: globalThis.Container;

	constructor(ctx: DurableObjectState, env: Env) {
		super(ctx, env);
		this.container = ctx.container!;
		void this.ctx.blockConcurrencyWhile(async () => {
			if (!this.container.running) this.container.start();
		});
	}

	async fetch(req: Request): Promise<Response> {
		return await this.container.getTcpPort(8080).fetch(req);
	}
}

// ---------------------------------------------------------------------------
// Worker fetch handler
// ---------------------------------------------------------------------------
function corsHeaders(env: Env): Record<string, string> {
	return {
		"Access-Control-Allow-Origin": env.ALLOWED_ORIGIN || "*",
		"Access-Control-Allow-Methods": "POST, GET, OPTIONS",
		"Access-Control-Allow-Headers": "Content-Type, X-API-Key",
	};
}

export default {
	async fetch(request: Request, env: Env): Promise<Response> {
		const url = new URL(request.url);

		// CORS preflight
		if (request.method === "OPTIONS") {
			return new Response(null, { status: 204, headers: corsHeaders(env) });
		}

		// Health check (no auth required)
		if (url.pathname === "/health" && request.method === "GET") {
			const container = env.MESH_PROCESSOR.get(
				env.MESH_PROCESSOR.idFromName("default")
			);
			const resp = await container.fetch(request);
			return new Response(resp.body, {
				status: resp.status,
				headers: { ...Object.fromEntries(resp.headers), ...corsHeaders(env) },
			});
		}

		// --- Auth gate (everything below requires API key) ---
		const apiKey = request.headers.get("X-API-Key");
		if (!apiKey || apiKey !== env.API_KEY) {
			return new Response(JSON.stringify({ error: "Unauthorized" }), {
				status: 401,
				headers: { "Content-Type": "application/json", ...corsHeaders(env) },
			});
		}

		// Process endpoint
		if (url.pathname === "/process" && request.method === "POST") {
			const container = env.MESH_PROCESSOR.get(
				env.MESH_PROCESSOR.idFromName("default")
			);
			const resp = await container.fetch(request);
			return new Response(resp.body, {
				status: resp.status,
				headers: { ...Object.fromEntries(resp.headers), ...corsHeaders(env) },
			});
		}

		return new Response(JSON.stringify({ error: "Not found" }), {
			status: 404,
			headers: { "Content-Type": "application/json", ...corsHeaders(env) },
		});
	},
} satisfies ExportedHandler<Env>;
