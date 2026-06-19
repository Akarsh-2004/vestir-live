/** Convert a Settings profile data-URL into a File for try-on uploads. */
export async function dataUrlToFile(dataUrl: string, filename = 'profile.jpg'): Promise<File | null> {
  if (!dataUrl.startsWith('data:')) return null;
  try {
    const res = await fetch(dataUrl);
    const blob = await res.blob();
    const type = blob.type || 'image/jpeg';
    return new File([blob], filename, { type });
  } catch {
    return null;
  }
}
