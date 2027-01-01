import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import compression from 'compression';
import axios from 'axios';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { fileURLToPath } from 'url';
import rateLimit from 'express-rate-limit';
import { google } from 'googleapis';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();

// Gzip every compressible response — the pipe-delimited CSVs shrink ~7-10x,
// which matters most for the large music/health files.
app.use(compression());

// Disk-backed cache for Drive downloads, so repeat requests within the TTL
// don't re-download the whole file from Google Drive. Disk (not memory):
// the full corpus is ~90MB and the Render instance is small.
const DRIVE_CACHE_DIR = path.join(os.tmpdir(), 'lifelog-drive-cache');
const DRIVE_CACHE_TTL_MS = Number(process.env.DRIVE_CACHE_TTL_MS) || 15 * 60 * 1000;
// The tracking file tells the mobile app which topics were updated, so it must
// be near-live; it is only a few KB.
const TRACKING_CACHE_TTL_MS = 60 * 1000;
const driveCacheTtl = (fileId) =>
    fileId === process.env.VITE_TRACKING_FILE_ID ? TRACKING_CACHE_TTL_MS : DRIVE_CACHE_TTL_MS;
fs.mkdirSync(DRIVE_CACHE_DIR, { recursive: true });

// Drive file IDs are URL-safe base64-ish; anything else is rejected before
// it can touch the filesystem path below.
const DRIVE_FILE_ID_RE = /^[a-zA-Z0-9_-]+$/;

const driveCachePath = (fileId) => path.join(DRIVE_CACHE_DIR, `${fileId}.csv`);

// De-duplicates concurrent downloads of the same file.
const driveDownloadsInflight = new Map();

// Authenticated Drive client, used once GOOGLE_SERVICE_ACCOUNT_KEY_BASE64 is set
// (service account JSON key, base64-encoded to survive env var UIs safely).
// Falls back to the public uc?export=download URL for any file not yet
// re-shared with the service account / still "anyone with the link".
let driveClient = null;
if (process.env.GOOGLE_SERVICE_ACCOUNT_KEY_BASE64) {
    const serviceAccountKey = JSON.parse(
        Buffer.from(process.env.GOOGLE_SERVICE_ACCOUNT_KEY_BASE64, 'base64').toString('utf8')
    );
    const auth = new google.auth.GoogleAuth({
        credentials: serviceAccountKey,
        scopes: ['https://www.googleapis.com/auth/drive.readonly']
    });
    driveClient = google.drive({ version: 'v3', auth });
}

// HTTP Basic Auth with role-based access
// AUTH_USER/AUTH_PASS = full access
// GUEST_USER/GUEST_PASS = limited access (reading, movies, podcasts, shows only)
// No prototype: otherwise a username like 'constructor' finds a built-in function
const users = Object.create(null);
if (process.env.AUTH_USER && process.env.AUTH_PASS) {
    users[process.env.AUTH_USER] = { pass: process.env.AUTH_PASS, role: 'admin' };
}
if (process.env.GUEST_USER && process.env.GUEST_PASS) {
    users[process.env.GUEST_USER] = { pass: process.env.GUEST_PASS, role: 'guest' };
}

// Pages allowed for guest users
const GUEST_ALLOWED_PAGES = ['/', '/reading', '/movies', '/podcasts', '/shows'];

// Files behind those pages: the only ones guests can download
const GUEST_ALLOWED_FILES = new Set([
    'READING', 'READING_BOOKS', 'READING_SESSIONS', 'MOVIES', 'TRAKT', 'PODCASTS', 'SHOWS', 'TRACKING',
].map(name => process.env[`VITE_${name}_FILE_ID`]).filter(Boolean));

if (process.env.NODE_ENV === 'production' && Object.keys(users).length > 0) {
    app.use((req, res, next) => {
        const authHeader = req.headers.authorization;

        if (!authHeader || !authHeader.startsWith('Basic ')) {
            res.setHeader('WWW-Authenticate', 'Basic realm="LifeLog Dashboard"');
            return res.status(401).send('Authentication required');
        }

        const base64Credentials = authHeader.split(' ')[1];
        const credentials = Buffer.from(base64Credentials, 'base64').toString('utf8');
        const separator = credentials.indexOf(':');
        const username = credentials.slice(0, Math.max(separator, 0));
        const password = credentials.slice(separator + 1);

        const user = users[username];
        if (separator > 0 && user && user.pass === password) {
            req.userRole = user.role;
            return next();
        }

        res.setHeader('WWW-Authenticate', 'Basic realm="LifeLog Dashboard"');
        return res.status(401).send('Invalid credentials');
    });

    // Role-based page access (check before serving static files)
    app.use((req, res, next) => {
        // Skip API routes - they're handled separately
        if (req.path.startsWith('/api/')) {
            return next();
        }

        // Admin has full access
        if (req.userRole === 'admin') {
            return next();
        }

        // Guest: check if page is allowed
        if (req.userRole === 'guest') {
            const isAllowed = GUEST_ALLOWED_PAGES.some(page =>
                req.path === page || req.path.startsWith(page + '/')
            );
            // Also allow static assets (js, css, images, fonts)
            const isStaticAsset = /\.(js|css|png|jpg|jpeg|gif|svg|ico|woff|woff2|ttf|eot)$/i.test(req.path);

            if (isAllowed || isStaticAsset) {
                return next();
            }

            return res.status(403).send('Access denied - this page is not available for guest accounts');
        }

        next();
    });
}

// CORS configuration - restrict to allowed origin in production
const corsOptions = {
  origin: process.env.ALLOWED_ORIGIN || 'http://localhost:5173',
  credentials: true
};
app.use(cors(corsOptions));

// Rate limiting for API endpoints
const limiter = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 100, // limit each IP to 100 requests per windowMs
  message: 'Too many requests, please try again later.'
});
app.use('/api/', limiter);

// API endpoint to get current user role and allowed pages
app.get('/api/user-info', (req, res) => {
    // In development, return admin role
    if (process.env.NODE_ENV !== 'production') {
        return res.json({ role: 'admin', allowedPages: null });
    }

    // Return guest restrictions
    if (req.userRole === 'guest') {
        return res.json({
            role: 'guest',
            allowedPages: GUEST_ALLOWED_PAGES
        });
    }

    // Admin has full access
    return res.json({ role: 'admin', allowedPages: null });
});

// Downloads a Drive file to the cache dir (atomic tmp-file + rename).
// Prefers the authenticated service-account stream; falls back to the
// legacy public uc?export=download URL for files not yet re-shared.
async function downloadDriveFileToCache(fileId) {
    const cachePath = driveCachePath(fileId);
    const tmpPath = `${cachePath}.tmp-${process.pid}-${Date.now()}`;

    try {
        if (driveClient) {
            try {
                const driveRes = await driveClient.files.get(
                    { fileId, alt: 'media' },
                    { responseType: 'stream', timeout: 60000 }
                );
                await new Promise((resolve, reject) => {
                    const out = fs.createWriteStream(tmpPath);
                    driveRes.data.on('error', reject);
                    out.on('error', reject);
                    out.on('finish', resolve);
                    driveRes.data.pipe(out);
                });
                await fs.promises.rename(tmpPath, cachePath);
                return cachePath;
            } catch (error) {
                console.error(`Authenticated Drive fetch failed for ${fileId}, falling back to public URL:`, error.message);
                // fall through to legacy public fetch below
            }
        }

        const response = await axios({
            url: `https://drive.google.com/uc?export=download&id=${fileId}`,
            method: 'GET',
            responseType: 'text',
            timeout: 60000, // 60 seconds timeout
            maxContentLength: 100 * 1024 * 1024, // 100MB max
            maxBodyLength: 100 * 1024 * 1024 // 100MB max
        });
        await fs.promises.writeFile(tmpPath, response.data);
        await fs.promises.rename(tmpPath, cachePath);
        return cachePath;
    } finally {
        fs.promises.unlink(tmpPath).catch(() => {});
    }
}

// API endpoint for Google Drive files
app.get('/api/google-drive/:fileId', async (req, res) => {
    const fileId = req.params.fileId;

    if (!DRIVE_FILE_ID_RE.test(fileId)) {
        return res.status(400).send('Invalid file id');
    }

    if (req.userRole === 'guest' && !GUEST_ALLOWED_FILES.has(fileId)) {
        return res.status(403).send('Access denied - this data is not available for guest accounts');
    }

    const cachePath = driveCachePath(fileId);

    const sendCached = () =>
        res.sendFile(cachePath, {
            // sendFile sets ETag/Last-Modified and answers If-None-Match with
            // 304 by itself; clients cache but revalidate on each request.
            headers: {
                'Content-Type': 'text/plain; charset=utf-8',
                'Cache-Control': 'public, max-age=0, must-revalidate',
            },
        });

    const cacheStat = await fs.promises.stat(cachePath).catch(() => null);
    if (cacheStat && Date.now() - cacheStat.mtimeMs < driveCacheTtl(fileId)) {
        return sendCached();
    }

    if (process.env.NODE_ENV !== 'production') {
        console.log(`Fetching Google Drive file: ${fileId}`);
    }

    try {
        let download = driveDownloadsInflight.get(fileId);
        if (!download) {
            download = downloadDriveFileToCache(fileId).finally(() =>
                driveDownloadsInflight.delete(fileId)
            );
            driveDownloadsInflight.set(fileId, download);
        }
        await download;
        return sendCached();
    } catch (error) {
        console.error(`Error fetching file:`, error.message);
        // Serve a stale cached copy rather than failing outright.
        if (cacheStat) {
            return sendCached();
        }
        if (error.code === 'ECONNABORTED') {
            res.status(504).send('Request timeout - file too large or connection slow');
        } else if (error.response) {
            res.status(error.response.status).send(error.response.data);
        } else {
            res.status(500).send(error.message);
        }
    }
});

// Serve static files in production
if (process.env.NODE_ENV === 'production') {
    app.use(express.static(path.join(__dirname, 'dist')));

    // Handle React Router - serve index.html for all non-API routes
    app.get('*', (req, res, next) => {
        if (req.path.startsWith('/api/')) {
            return next();
        }
        res.sendFile(path.join(__dirname, 'dist', 'index.html'));
    });
}

const PORT = process.env.PORT || 3001;
app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on port ${PORT}`);
});
