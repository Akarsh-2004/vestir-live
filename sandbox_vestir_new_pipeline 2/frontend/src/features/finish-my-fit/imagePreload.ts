const loaded = new Set<string>();
const inflight = new Map<string, Promise<void>>();

export function preloadImage(url: string): Promise<void> {
  if (!url || loaded.has(url)) return Promise.resolve();

  const existing = inflight.get(url);
  if (existing) return existing;

  const promise = new Promise<void>((resolve) => {
    const img = new Image();
    img.onload = () => {
      loaded.add(url);
      inflight.delete(url);
      resolve();
    };
    img.onerror = () => {
      inflight.delete(url);
      resolve();
    };
    img.src = url;
  });

  inflight.set(url, promise);
  return promise;
}

export function preloadImages(urls: string[]): Promise<void> {
  const unique = [...new Set(urls.filter(Boolean))];
  if (unique.length === 0) return Promise.resolve();
  return Promise.all(unique.map(preloadImage)).then(() => undefined);
}

export function isImagePreloaded(url: string): boolean {
  return !url || loaded.has(url);
}
