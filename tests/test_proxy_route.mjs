import assert from "node:assert/strict";
import test from "node:test";
import { GET, POST } from "../frontend/app/api/[...path]/route.ts";

function request(path, { method = "GET", search = "" } = {}) {
  const body = method === "GET" || method === "HEAD" ? null : new ReadableStream();
  return {
    method,
    body,
    headers: new Headers({ accept: "application/json" }),
    nextUrl: { search },
    signal: new AbortController().signal,
  };
}

async function call(path, response, options = {}) {
  const original = globalThis.fetch;
  const seen = [];
  globalThis.fetch = async url => {
    seen.push(String(url));
    return response;
  };
  try {
    const method = options.method === "POST" ? POST : GET;
    const result = await method(request(path, options), { params: Promise.resolve({ path }) });
    return { result, seen };
  } finally {
    globalThis.fetch = original;
  }
}

test("mounted rebalance, income and stress routes are forwarded", async () => {
  for (const domain of ["rebalance", "income", "stress"]) {
    const { result, seen } = await call([domain, "plan"], Response.json({ ok: true }), { method: "POST" });
    assert.equal(result.status, 200);
    assert.ok(seen[0].includes(`/api/${domain}/plan`), `${domain} should be allowed`);
  }
});

test("backend cache metadata is forwarded instead of being overwritten", async () => {
  const response = new Response("{}", {
    headers: {
      "content-type": "application/json",
      "cache-control": "public, max-age=30, stale-while-revalidate=120",
      etag: '"abc"',
      "retry-after": "5",
    },
  });
  const { result } = await call(["universe"], response);
  assert.equal(result.headers.get("cache-control"), "public, max-age=30, stale-while-revalidate=120");
  assert.equal(result.headers.get("etag"), '"abc"');
  assert.equal(result.headers.get("retry-after"), "5");
});

test("owned responses without a policy default to no-store", async () => {
  const { result } = await call(["session"], new Response("{}"));
  assert.equal(result.headers.get("cache-control"), "no-store");
});

test("unknown domains are still rejected before any upstream call", async () => {
  const original = globalThis.fetch;
  let fetched = false;
  globalThis.fetch = async () => {
    fetched = true;
    return new Response("{}");
  };
  try {
    const result = await GET(request(["admin"]), { params: Promise.resolve({ path: ["admin"] }) });
    assert.equal(result.status, 404);
    assert.equal(fetched, false);
  } finally {
    globalThis.fetch = original;
  }
});
