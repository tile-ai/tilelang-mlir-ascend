import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const packageRoot = fileURLToPath(new URL('../', import.meta.url));

function npmRunner(env) {
  // npm exec supplies the npm CLI that launched the wizard, including on Windows.
  if (env.npm_execpath && path.basename(env.npm_execpath) === 'npm-cli.js') {
    return [process.execPath, env.npm_execpath];
  }
  if (process.platform === 'win32') {
    const shim = execFileSync('where.exe', ['npm.cmd'], { encoding: 'utf8', env }).split(/\r?\n/)[0];
    return [process.execPath, path.join(path.dirname(shim), 'node_modules/npm/bin/npm-cli.js')];
  }
  return ['npm'];
}

export function installGlobalCli(env = process.env) {
  const [command, ...prefix] = npmRunner(env);
  function npm(args, cwd) {
    return execFileSync(command, [...prefix, ...args], {
      cwd, env, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'],
    }).trim();
  }
  const globalRoot = npm(['root', '--global']);
  const installed = path.join(globalRoot, 'tilelang-harness');
  if (fs.existsSync(installed) && fs.realpathSync(installed) === fs.realpathSync(packageRoot)) return;

  // Install the exact running bundle as a tarball. Its executable must survive
  // eviction of the npx cache, even when both revisions report the same version.
  const staging = fs.mkdtempSync(path.join(os.tmpdir(), 'tilelang-harness-setup-'));
  try {
    npm(['pack', '--ignore-scripts', '--pack-destination', staging], packageRoot);
    const [archive] = fs.readdirSync(staging);
    try {
      npm(['install', '--global', '--offline', '--ignore-scripts', '--no-audit', '--no-fund',
        path.join(staging, archive)], staging);
    } catch (error) {
      if (!/\b(EACCES|EPERM)\b/.test(String(error.stderr ?? error.message))) throw error;
      const fix = process.platform === 'win32'
        ? 'Configure npm to use a writable user prefix and add that directory to PATH.'
        : 'For a user prefix, run npm config set prefix "$HOME/.npm-global" and add "$HOME/.npm-global/bin" to PATH.';
      throw new Error(`npm could not write the CLI installation (global root: ${globalRoot}). ${fix} Retry setup, or use "npx github:tile-ai/tilelang-harness init" to install only skills.`, { cause: error });
    }
  } finally {
    fs.rmSync(staging, { recursive: true, force: true });
  }
}
