/**
 * DataContext - lazy-loaded CSV data cache.
 *
 * Mirrors the website's DataContext pattern: each key loads on demand,
 * cached in memory for the session — and on disk across sessions
 * (stale-while-revalidate): a cached dataset renders immediately, then
 * revalidates against the backend's ETag in the background when older
 * than CACHE_TTL_MS.
 *
 * `fetchData` is a STABLE reference (empty deps) so consumers can put it
 * in useEffect dependency arrays without causing re-render loops.
 * Current state is read via a ref, not closure, to avoid stale reads.
 */

import React, { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react';

import { DRIVE_FILES, DriveFileKey } from '../config/config';
import {
  fetchCsvText,
  parseCsv,
  readCsvCache,
  touchCsvCacheMeta,
  writeCsvCache,
} from '../utils/csvLoader';

// Data only changes when the Python pipeline runs, so a long TTL is fine;
// within it, cached data is served without any network traffic at all.
const CACHE_TTL_MS = 6 * 60 * 60 * 1000;

type DataKey = Lowercase<DriveFileKey>;

const KEY_TO_FILE: Record<DataKey, DriveFileKey> = {
  reading_books: 'READING_BOOKS',
  reading_sessions: 'READING_SESSIONS',
  music: 'MUSIC',
  movies: 'MOVIES',
  trakt: 'TRAKT',
  podcasts: 'PODCASTS',
  shows: 'SHOWS',
  health_daily: 'HEALTH_DAILY',
  health_hourly: 'HEALTH_HOURLY',
  nutrition: 'NUTRITION',
  finances: 'FINANCES',
  tracking: 'TRACKING',
};

interface DatasetState {
  data: any[];
  loading: boolean;
  loaded: boolean;
  error?: string;
}

interface DataContextValue {
  datasets: Partial<Record<DataKey, DatasetState>>;
  fetchData: (key: DataKey, opts?: { force?: boolean }) => Promise<void>;
}

const DataContext = createContext<DataContextValue | undefined>(undefined);

export const DataProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [datasets, setDatasets] = useState<Partial<Record<DataKey, DatasetState>>>({});
  const datasetsRef = useRef(datasets);
  datasetsRef.current = datasets;
  const inflight = useRef<Partial<Record<DataKey, Promise<void>>>>({});

  // STABLE reference — empty deps. Reads current state via ref, not closure.
  const fetchData = useCallback(async (key: DataKey, opts: { force?: boolean } = {}) => {
    const current = datasetsRef.current[key];

    if (!opts.force && current?.loaded && !current.error) return;
    if (current?.loading) return;
    // Do NOT auto-retry on error — must call with force:true
    if (!opts.force && current?.error) return;
    if (inflight.current[key]) return inflight.current[key];

    const fileKey = KEY_TO_FILE[key];
    const fileId = DRIVE_FILES[fileKey];

    setDatasets((prev) => ({
      ...prev,
      [key]: { data: [], loading: true, loaded: false },
    }));

    const promise = (async () => {
      // Tracks whether cached data already reached the UI, so a failed
      // background revalidation doesn't blank out a working page.
      let servedFromCache = false;
      try {
        const cached = opts.force ? null : await readCsvCache(fileId);

        if (cached) {
          const result = parseCsv(cached.text);
          setDatasets((prev) => ({
            ...prev,
            [key]: { data: result.data, loading: false, loaded: true },
          }));
          servedFromCache = true;

          // Fresh enough — no network at all.
          if (Date.now() - cached.meta.fetchedAt < CACHE_TTL_MS) return;
        }

        const fetched = await fetchCsvText(fileId, cached?.meta.etag);

        if (fetched.status === 'not-modified') {
          // Content unchanged on the server; restart the TTL clock.
          touchCsvCacheMeta(fileId);
          return;
        }

        const result = parseCsv(fetched.text);
        setDatasets((prev) => ({
          ...prev,
          [key]: { data: result.data, loading: false, loaded: true },
        }));
        writeCsvCache(fileId, fetched.text, fetched.etag);
      } catch (err: any) {
        if (servedFromCache) {
          // Stale-but-usable data is already on screen; keep it.
          console.warn(`Background revalidation failed for ${key}:`, err?.message);
          return;
        }
        setDatasets((prev) => ({
          ...prev,
          [key]: {
            data: [],
            loading: false,
            loaded: false,
            error: err?.message ?? 'Load failed',
          },
        }));
      } finally {
        delete inflight.current[key];
      }
    })();

    inflight.current[key] = promise;
    return promise;
  }, []);

  const value = useMemo(() => ({ datasets, fetchData }), [datasets, fetchData]);

  return <DataContext.Provider value={value}>{children}</DataContext.Provider>;
};

export function useData(): DataContextValue {
  const ctx = useContext(DataContext);
  if (!ctx) throw new Error('useData must be used inside <DataProvider>');
  return ctx;
}

export type { DataKey };
