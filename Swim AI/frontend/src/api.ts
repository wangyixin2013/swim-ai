export async function api<T>(route: string, options?: RequestInit): Promise<T> {
  const r = await fetch("/api/" + route, options);
  if (!r.ok) {
    const b = await r.json().catch(() => ({}));
    throw new Error(
      typeof b.detail === "string"
        ? b.detail
        : "Request failed. Check the server terminal.",
    );
  }
  return r.status === 204 ? (undefined as T) : r.json();
}
