/**
 * DataContext - lazy-loaded CSV data cache.
 *
 * Mirrors the website's DataContext pattern: each key loads on demand,
 * cached in memory for the session — and on disk across sessions
 * (stale-while-revalidate): a cached dataset renders immediately, then
 * revalidates against the backend's ETag in the background when older
 * than CACHE_TTL_MS, or when the tracking file shows the pipeline has updated
 * that topic since (see utils/freshness.ts).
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
import { isOutdated, topicRunsFromTracking, type TopicRuns } from '../utils/freshness';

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

interface FetchOptions {
  /** Refetch from scratch, showing the loading state. */
  force?: boolean;
  /** Ask the backend for a newer version while the current data stays on screen. */
  revalidate?: boolean;
}

interface DataContextValue {
  datasets: Partial<Record<DataKey, DatasetState>>;
  fetchData: (key: DataKey, opts?: FetchOptions) => Promise<void>;
  /** Checks the tracking file, then refetches the loaded datasets it shows as updated. */
  refresh: () => Promise<void>;
}

const DataContext = createContext<DataContextValue | undefined>(undefined);

export const DataProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [datasets, setDatasets] = useState<Partial<Record<DataKey, DatasetState>>>({});
  const datasetsRef = useRef(datasets);
  datasetsRef.current = datasets;
  const inflight = useRef<Partial<Record<DataKey, Promise<void>>>>({});

  // Version of each dataset currently in memory.
  const versions = useRef<Partial<Record<DataKey, { etag?: string; sourceAt?: number }>>>({});
  const topicRuns = useRef<TopicRuns>({});

  // STABLE reference — empty deps. Reads current state via ref, not closure.
  const fetchData = useCallback(async (key: DataKey, opts: FetchOptions = {}) => {
    const current = datasetsRef.current[key];

    if (inflight.current[key]) return inflight.current[key];
    if (!opts.force && !opts.revalidate) {
      if (current?.loaded && !current.error) return;
      // Do NOT auto-retry on error — must call with force/revalidate
      if (current?.error) return;
    }

    const fileId = DRIVE_FILES[KEY_TO_FILE[key]];
    // A revalidation leaves what is on screen alone until new data arrives.
    const inMemory = !!opts.revalidate && !opts.force && !!current?.loaded;

    if (!inMemory) {
      setDatasets((prev) => ({
        ...prev,
        [key]: { data: [], loading: true, loaded: false },
      }));
    }

    const show = (text: string, version: { etag?: string; sourceAt?: number }) => {
      const { data } = parseCsv(text);
      versions.current[key] = version;
      if (key === 'tracking') topicRuns.current = topicRunsFromTracking(data);
      setDatasets((prev) => ({ ...prev, [key]: { data, loading: false, loaded: true } }));
    };

    const promise = (async () => {
      // Tracks whether usable data is already on screen, so a failed
      // background revalidation doesn't blank out a working page.
      let hasData = inMemory;
      try {
        let etag = inMemory ? versions.current[key]?.etag : undefined;

        if (!inMemory && !opts.force) {
          const cached = await readCsvCache(fileId);
          if (cached) {
            show(cached.text, cached.meta);
            hasData = true;
            etag = cached.meta.etag;

            // Fresh enough — no network at all. The tracking file is tiny and
            // tells whether the rest is fresh, so it is always revalidated.
            if (
              key !== 'tracking' &&
              Date.now() - cached.meta.fetchedAt < CACHE_TTL_MS &&
              !isOutdated(key, cached.meta.sourceAt, topicRuns.current)
            ) {
              return;
            }
          }
        }

        const fetched = await fetchCsvText(fileId, etag);

        if (fetched.status === 'not-modified') {
          // Content unchanged on the server; restart the TTL clock.
          touchCsvCacheMeta(fileId);
          return;
        }

        show(fetched.text, fetched);
        writeCsvCache(fileId, fetched.text, fetched.etag, fetched.sourceAt);
      } catch (err: any) {
        if (hasData) {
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

  const refresh = useCallback(async () => {
    await fetchData('tracking', { revalidate: true });
    // Not awaited: these can be large, and pages keep showing the old data
    // until the new data is in. Datasets not opened yet are checked on open.
    for (const key of Object.keys(versions.current) as DataKey[]) {
      if (isOutdated(key, versions.current[key]?.sourceAt, topicRuns.current)) {
        fetchData(key, { revalidate: true });
      }
    }
  }, [fetchData]);

  const value = useMemo(() => ({ datasets, fetchData, refresh }), [datasets, fetchData, refresh]);

  return <DataContext.Provider value={value}>{children}</DataContext.Provider>;
};

export function useData(): DataContextValue {
  const ctx = useContext(DataContext);
  if (!ctx) throw new Error('useData must be used inside <DataProvider>');
  return ctx;
}

export type { DataKey };
