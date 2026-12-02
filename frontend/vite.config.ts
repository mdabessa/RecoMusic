import fs from 'node:fs';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const MIME_TYPES: Record<string, string> = {
  '.parquet': 'application/octet-stream',
  '.json': 'application/json',
  '.png': 'image/png',
};

function parseByteRange(
  rangeHeader: string,
  totalSize: number,
): { start: number; end: number } | 'unsatisfiable' | null {
  if (!rangeHeader.startsWith('bytes=')) {
    return null;
  }

  const spec = rangeHeader.slice('bytes='.length).split(',')[0]?.trim();
  if (!spec) {
    return null;
  }

  const dashIdx = spec.indexOf('-');
  if (dashIdx === -1) {
    return null;
  }

  const startStr = spec.slice(0, dashIdx).trim();
  const endStr = spec.slice(dashIdx + 1).trim();

  if (totalSize === 0) {
    return 'unsatisfiable';
  }

  let start: number;
  let end: number;

  if (startStr === '') {
    if (endStr === '') {
      return null;
    }
    const suffixLength = Number(endStr);
    if (!Number.isInteger(suffixLength) || suffixLength <= 0) {
      return 'unsatisfiable';
    }
    start = Math.max(0, totalSize - suffixLength);
    end = totalSize - 1;
  } else {
    start = Number(startStr);
    if (!Number.isInteger(start) || start < 0) {
      return 'unsatisfiable';
    }
    if (endStr === '') {
      end = totalSize - 1;
    } else {
      end = Number(endStr);
      if (!Number.isInteger(end)) {
        return 'unsatisfiable';
      }
      end = Math.min(end, totalSize - 1);
    }
  }

  if (start >= totalSize || end < start) {
    return 'unsatisfiable';
  }

  return { start, end };
}

function createArtifactsMiddleware(artifactsDir: string) {
  const resolvedRoot = path.resolve(artifactsDir);

  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url;
    if (!rawUrl) {
      next();
      return;
    }

    const pathname = rawUrl.split('?')[0] ?? '';
    if (!pathname.startsWith('/data/')) {
      next();
      return;
    }

    const method = req.method?.toUpperCase() ?? 'GET';
    if (method !== 'GET' && method !== 'HEAD') {
      res.statusCode = 405;
      res.setHeader('Allow', 'GET, HEAD');
      res.end('Method Not Allowed');
      return;
    }

    let relativePath: string;
    try {
      relativePath = decodeURIComponent(pathname.slice('/data/'.length));
    } catch {
      res.statusCode = 400;
      res.end('Bad Request');
      return;
    }

    if (relativePath.includes('\0')) {
      res.statusCode = 403;
      res.end('Forbidden');
      return;
    }

    const targetPath = path.resolve(resolvedRoot, relativePath);
    if (targetPath !== resolvedRoot && !targetPath.startsWith(resolvedRoot + path.sep)) {
      res.statusCode = 403;
      res.end('Forbidden');
      return;
    }

    let stat: fs.Stats;
    try {
      stat = fs.statSync(targetPath);
    } catch {
      res.statusCode = 404;
      res.end('Not Found');
      return;
    }

    if (!stat.isFile()) {
      res.statusCode = 404;
      res.end('Not Found');
      return;
    }

    const totalSize = stat.size;
    const ext = path.extname(targetPath).toLowerCase();
    const contentType = MIME_TYPES[ext] ?? 'application/octet-stream';

    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Content-Type', contentType);

    const rangeHeader = req.headers.range;
    if (typeof rangeHeader === 'string') {
      const parsed = parseByteRange(rangeHeader, totalSize);
      if (parsed === 'unsatisfiable') {
        res.statusCode = 416;
        res.setHeader('Content-Range', `bytes */${totalSize}`);
        res.end();
        return;
      }

      if (parsed !== null) {
        const { start, end } = parsed;
        res.statusCode = 206;
        res.setHeader('Content-Range', `bytes ${start}-${end}/${totalSize}`);
        res.setHeader('Content-Length', String(end - start + 1));

        if (method === 'HEAD') {
          res.end();
          return;
        }

        const stream = fs.createReadStream(targetPath, { start, end });
        stream.on('error', () => {
          if (!res.headersSent) {
            res.statusCode = 500;
          }
          res.end();
        });
        stream.pipe(res);
        return;
      }
    }

    res.statusCode = 200;
    res.setHeader('Content-Length', String(totalSize));

    if (method === 'HEAD') {
      res.end();
      return;
    }

    const stream = fs.createReadStream(targetPath);
    stream.on('error', () => {
      if (!res.headersSent) {
        res.statusCode = 500;
      }
      res.end();
    });
    stream.pipe(res);
  };
}

function localArtifactsPlugin(): Plugin {
  const artifactsDir = path.resolve(__dirname, '../data/artifacts');
  const middleware = createArtifactsMiddleware(artifactsDir);

  return {
    name: 'recomusic-local-artifacts',
    configureServer(server) {
      server.middlewares.use(middleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}

export default defineConfig({
  plugins: [react(), localArtifactsPlugin()],
  optimizeDeps: {
    exclude: ['@duckdb/duckdb-wasm'],
  },
  build: {
    chunkSizeWarningLimit: 2000,
  },
});
