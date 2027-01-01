/**
 * CSV loading utilities.
 *
 * Fetches pipe-delimited UTF-8 CSVs from the Express backend (same endpoint
 * as the website: /api/google-drive/:fileId) and parses them with Papa Parse.
 *
 * Raw CSV text is cached on disk (expo-file-system cache directory) with a
 * sidecar meta file holding the server ETag + fetch time, so DataContext can
 * serve instantly from disk and revalidate with If-None-Match in the
 * background. See DataContext.fetchData for the stale-while-revalidate flow.
 */

import axios from 'axios';
import Papa from 'papaparse';
// Legacy API on purpose: async string read/write; the new File API is sync
// and would block the JS thread for the big CSVs.
import * as FileSystem from 'expo-file-system/legacy';

import { API_AUTH, getDriveDownloadUrl } from '../config/config';

export interface CsvLoadResult<T> {
  data: T[];
  fields: string[];
  errors: Papa.ParseError[];
}

export interface CsvCacheMeta {
  etag?: string;
  fetchedAt: number;
  /** When the backend pulled this copy from Drive (its Last-Modified header). */
  sourceAt?: number;
}

export type CsvFetchResult =
  | { status: 'ok'; text: string; etag?: string; sourceAt: number }
  | { status: 'not-modified' };

const CACHE_DIR = `${FileSystem.cacheDirectory}csv-cache/`;

const cacheFileUri = (fileId: string) => `${CACHE_DIR}${fileId}.csv`;
const cacheMetaUri = (fileId: string) => `${CACHE_DIR}${fileId}.meta.json`;

const ensureCacheDir = async (): Promise<void> => {
  await FileSystem.makeDirectoryAsync(CACHE_DIR, { intermediates: true }).catch(() => {});
};

/** Returns the cached raw CSV + meta for a file, or null when absent/corrupt. */
export async function readCsvCache(
  fileId: string,
): Promise<{ text: string; meta: CsvCacheMeta } | null> {
  try {
    const [text, metaRaw] = await Promise.all([
      FileSystem.readAsStringAsync(cacheFileUri(fileId)),
      FileSystem.readAsStringAsync(cacheMetaUri(fileId)),
    ]);
    const meta = JSON.parse(metaRaw) as CsvCacheMeta;
    if (typeof meta.fetchedAt !== 'number') return null;
    return { text, meta };
  } catch {
    return null;
  }
}

export async function writeCsvCache(
  fileId: string,
  text: string,
  etag: string | undefined,
  sourceAt: number,
): Promise<void> {
  try {
    await ensureCacheDir();
    await FileSystem.writeAsStringAsync(cacheFileUri(fileId), text);
    const meta: CsvCacheMeta = { etag, fetchedAt: Date.now(), sourceAt };
    await FileSystem.writeAsStringAsync(cacheMetaUri(fileId), JSON.stringify(meta));
  } catch {
    // Cache writes are best-effort; the data is already in memory.
  }
}

/** Resets the cache clock after a 304 (content unchanged, ETag still valid). */
export async function touchCsvCacheMeta(fileId: string): Promise<void> {
  try {
    const raw = await FileSystem.readAsStringAsync(cacheMetaUri(fileId));
    const meta = JSON.parse(raw) as CsvCacheMeta;
    meta.fetchedAt = Date.now();
    await FileSystem.writeAsStringAsync(cacheMetaUri(fileId), JSON.stringify(meta));
  } catch {
    // best-effort
  }
}

const buildAuthHeader = (): string | undefined => {
  const { username, password } = API_AUTH;
  if (!username || !password) return undefined;
  // React Native runtime has btoa; fall back to Buffer for tests.
  const encode =
    typeof btoa === 'function'
      ? btoa
      : (s: string) => Buffer.from(s, 'utf-8').toString('base64');
  return `Basic ${encode(`${username}:${password}`)}`;
};

/**
 * Fetches the raw CSV text. When `etag` is given, sends If-None-Match so the
 * server can answer 304 and skip the download entirely.
 */
export async function fetchCsvText(fileId: string, etag?: string): Promise<CsvFetchResult> {
  if (!fileId) {
    throw new Error('fetchCsvText called with empty fileId');
  }

  const url = getDriveDownloadUrl(fileId);
  const authHeader = buildAuthHeader();

  const headers: Record<string, string> = {};
  if (authHeader) headers.Authorization = authHeader;
  if (etag) headers['If-None-Match'] = etag;

  const response = await axios.get<string>(url, {
    responseType: 'text',
    headers,
    timeout: 60_000,
    validateStatus: (status) => (status >= 200 && status < 300) || status === 304,
  });

  if (response.status === 304) {
    return { status: 'not-modified' };
  }

  const responseEtag = (response.headers?.etag as string | undefined) ?? undefined;
  const lastModified = Date.parse(String(response.headers?.['last-modified'] ?? ''));
  return {
    status: 'ok',
    text: response.data,
    etag: responseEtag,
    sourceAt: Number.isNaN(lastModified) ? Date.now() : lastModified,
  };
}

/** Download + parse in one go, bypassing the cache. */
export async function fetchCsv<T = Record<string, unknown>>(
  fileId: string,
): Promise<CsvLoadResult<T>> {
  const result = await fetchCsvText(fileId);
  if (result.status !== 'ok') {
    throw new Error('Unexpected 304 response without an If-None-Match request');
  }
  return parseCsv<T>(result.text);
}

export function parseCsv<T = Record<string, unknown>>(
  raw: string,
): CsvLoadResult<T> {
  // Strip control chars / null bytes like the website does.
  const cleaned = raw.replace(/\u0000/g, '');

  const parsed = Papa.parse<T>(cleaned, {
    header: true,
    delimiter: '|',
    dynamicTyping: true,
    skipEmptyLines: true,
    transformHeader: (h) => h.trim(),
  });

  return {
    data: parsed.data,
    fields: parsed.meta.fields ?? [],
    errors: parsed.errors,
  };
}
