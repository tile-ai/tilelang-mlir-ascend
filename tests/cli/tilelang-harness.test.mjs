import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  CORE_SKILL_NAMES,
  END_MARKER,
  MANIFEST_SCHEMA_V1,
  MANIFEST_SCHEMA_V2,
  SKILL_NAMES,
  START_MARKER,
  adoptLegacy,
  applyUpgrade,
  atomicWrite,
  discoverTargets,
  doctorWorkspace,
  encodeCanonicalJson,
  installWorkspace,
  prepareUpgrade,
  runTransaction,
  sha256,
  uninstallWorkspace,
} from '../../src/bundle.mjs';
import { HOSTS, parseHostList, resolveHost } from '../../src/hosts.mjs';
import { main } from '../../src/cli.mjs';
import {
  applyMenuKey,
  applyScopeKey,
  createHostMenuState,
  createScopeMenuState,
  renderBanner,
  renderHostMenu,
  renderScopeMenu,
  validateSelection,
} from '../../src/prompt.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const ASCEND_SKILLS = ['ascend950-device-profiling', 'ascend950-simulation', 'tilelang-ascend-generation'];
const BIN_PATH = path.join(REPO_ROOT, 'bin', 'tilelang-harness.js');

function withTempDir(fn) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'tilelang-harness-test-'));
  let result;
  try {
    result = fn(dir);
  } catch (err) {
    fs.rmSync(dir, { recursive: true, force: true });
    throw err;
  }
  if (result && typeof result.finally === 'function') {
    return result.finally(() => fs.rmSync(dir, { recursive: true, force: true }));
  }
  fs.rmSync(dir, { recursive: true, force: true });
  return result;
}

function runBin(bin, args, cwd) {
  return withTempDir((tmp) => {
    const output = path.join(tmp, 'stdout');
    const fd = fs.openSync(output, 'w');
    try {
      const proc = spawnSync(process.execPath, [bin, ...args], {
        cwd, encoding: 'utf8', stdio: ['ignore', fd, 'pipe'],
      });
      assert.ifError(proc.error);
      assert.equal(proc.status, 0, proc.stderr);
    } finally {
      fs.closeSync(fd);
    }
    return fs.readFileSync(output, 'utf8');
  });
}

function makeFixtureBundle(root, { skillText = 'old', entryBody = 'old' } = {}) {
  const assetsRoot = path.join(root, 'assets');
  const skillDir = path.join(assetsRoot, 'skills', 'harness-example');
  fs.mkdirSync(skillDir, { recursive: true });
  fs.writeFileSync(path.join(skillDir, 'SKILL.md'), skillText, 'utf8');
  const codexDir = path.join(assetsRoot, 'codex');
  fs.mkdirSync(codexDir, { recursive: true });
  fs.writeFileSync(
    path.join(codexDir, 'AGENTS.md'),
    `${START_MARKER}\n${entryBody}\n${END_MARKER}\n`,
    'utf8',
  );
  return assetsRoot;
}

async function runCliInProcess(argv, { stdin, homeDir } = {}) {
  let out = '';
  let err = '';
  const code = await main(argv, {
    stdin: stdin ?? { isTTY: false },
    stdout: { isTTY: false, write: (chunk) => { out += chunk; } },
    stderr: { isTTY: false, write: (chunk) => { err += chunk; } },
    homeDir,
  });
  return { code, stdout: out, stderr: err };
}

test('upgrade and rollback preserve unmanaged files and user AGENTS content', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    fs.writeFileSync(
      path.join(workspace, 'AGENTS.md'),
      `User instructions\n${START_MARKER}\nold\n${END_MARKER}\nTail\n`,
      'utf8',
    );

    installWorkspace({
      workspace,
      host: HOSTS.codex,
      assetsRoot,
      skillNames: ['harness-example'],
    });
    const personalPath = path.join(workspace, '.agents/skills/harness-example/personal.md');
    fs.writeFileSync(personalPath, 'keep me', 'utf8');

    // Update bundle to v2.
    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'new', 'utf8');
    fs.writeFileSync(
      path.join(assetsRoot, 'codex/AGENTS.md'),
      `${START_MARKER}\nnew\n${END_MARKER}\n`,
      'utf8',
    );

    const { plan } = prepareUpgrade({
      workspace,
      host: HOSTS.codex,
      assetsRoot,
      skillNames: ['harness-example'],
    });
    applyUpgrade({
      workspace,
      host: HOSTS.codex,
      planId: plan.id,
      assetsRoot,
      skillNames: ['harness-example'],
    });

    const skillPath = path.join(workspace, '.agents/skills/harness-example/SKILL.md');
    assert.equal(fs.readFileSync(skillPath, 'utf8'), 'new');
    assert.match(fs.readFileSync(path.join(workspace, 'AGENTS.md'), 'utf8'), /User instructions/);
    assert.match(fs.readFileSync(path.join(workspace, 'AGENTS.md'), 'utf8'), /Tail/);
    assert.equal(fs.readFileSync(personalPath, 'utf8'), 'keep me');

    const rolled = runTransaction({
      workspace,
      host: HOSTS.codex,
      transactionId: plan.id,
      rollback: true,
    });
    assert.equal(rolled.status, 'rolled_back');
    assert.equal(fs.readFileSync(skillPath, 'utf8'), 'old');
    assert.equal(fs.readFileSync(personalPath, 'utf8'), 'keep me');

    const { plan: nextPlan } = prepareUpgrade({
      workspace,
      host: HOSTS.codex,
      assetsRoot,
      skillNames: ['harness-example'],
    });
    assert.notEqual(nextPlan.id, plan.id);
  });
});

test('user-modified file rejects upgrade plan without modifying workspace', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    installWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });

    const skillPath = path.join(workspace, '.agents/skills/harness-example/SKILL.md');
    fs.writeFileSync(skillPath, 'user edit', 'utf8');
    const beforeAgents = fs.readFileSync(path.join(workspace, 'AGENTS.md'));

    assert.throws(
      () => prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] }),
      /user-modified/,
    );
    assert.deepEqual(fs.readFileSync(path.join(workspace, 'AGENTS.md')), beforeAgents);
  });
});

test('interrupted upgrade resumes cleanly without requiring source bundle', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    installWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });

    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'new', 'utf8');
    fs.writeFileSync(
      path.join(assetsRoot, 'codex/AGENTS.md'),
      `${START_MARKER}\nnew\n${END_MARKER}\n`,
      'utf8',
    );

    const { plan } = prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] });
    const agentsPath = path.join(workspace, 'AGENTS.md');
    const failingWriter = (filePath, data) => {
      if (path.resolve(filePath) === path.resolve(agentsPath)) {
        throw new Error('synthetic interruption');
      }
      return atomicWrite(filePath, data);
    };

    assert.throws(
      () => applyUpgrade({
        workspace,
        planId: plan.id,
        assetsRoot,
        skillNames: ['harness-example'],
        atomicWriter: failingWriter,
      }),
      /synthetic interruption/,
    );
    assert.equal(
      fs.readFileSync(path.join(workspace, '.agents/skills/harness-example/SKILL.md'), 'utf8'),
      'new',
    );

    // Doctor should report the interrupted transaction.
    const report = doctorWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });
    assert.equal(report.ok, false);
    assert.ok(report.installations[0].pending_transactions.length === 1);

    // Resume without source bundle.
    fs.rmSync(assetsRoot, { recursive: true, force: true });
    const resumed = runTransaction({ workspace, transactionId: plan.id });
    assert.equal(resumed.status, 'completed');
    assert.match(fs.readFileSync(agentsPath, 'utf8'), /\nnew\n/);
  });
});

test('interrupted rollback resumes in rollback direction', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    installWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });

    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'new', 'utf8');
    fs.writeFileSync(
      path.join(assetsRoot, 'codex/AGENTS.md'),
      `${START_MARKER}\nnew\n${END_MARKER}\n`,
      'utf8',
    );

    const { plan } = prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] });
    applyUpgrade({ workspace, planId: plan.id, assetsRoot, skillNames: ['harness-example'] });

    const agentsPath = path.join(workspace, 'AGENTS.md');
    const failingWriter = (filePath, data) => {
      if (path.resolve(filePath) === path.resolve(agentsPath)) {
        throw new Error('synthetic rollback interruption');
      }
      return atomicWrite(filePath, data);
    };

    assert.throws(
      () => runTransaction({
        workspace,
        transactionId: plan.id,
        rollback: true,
        atomicWriter: failingWriter,
      }),
      /synthetic rollback interruption/,
    );
    assert.equal(
      fs.readFileSync(path.join(workspace, '.agents/skills/harness-example/SKILL.md'), 'utf8'),
      'old',
    );

    // Resuming without rollback flag continues in rollback direction.
    const resumed = runTransaction({ workspace, transactionId: plan.id });
    assert.equal(resumed.status, 'rolled_back');
    assert.match(fs.readFileSync(agentsPath, 'utf8'), /\nold\n/);
  });
});

test('rollback refuses to overwrite post-upgrade user edits', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    installWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });

    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'new', 'utf8');
    fs.writeFileSync(
      path.join(assetsRoot, 'codex/AGENTS.md'),
      `${START_MARKER}\nnew\n${END_MARKER}\n`,
      'utf8',
    );
    const { plan } = prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] });
    applyUpgrade({ workspace, planId: plan.id, assetsRoot, skillNames: ['harness-example'] });

    fs.writeFileSync(path.join(workspace, '.agents/skills/harness-example/SKILL.md'), 'new user edit', 'utf8');
    assert.throws(
      () => runTransaction({ workspace, transactionId: plan.id, rollback: true }),
      /changed after/,
    );
    assert.match(fs.readFileSync(path.join(workspace, 'AGENTS.md'), 'utf8'), /\nnew\n/);
  });
});

test('changed source bundle invalidates reviewed upgrade plan', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    installWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });

    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'new', 'utf8');
    const { plan } = prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] });

    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'different', 'utf8');
    assert.throws(
      () => applyUpgrade({ workspace, planId: plan.id, assetsRoot, skillNames: ['harness-example'] }),
      /plan changed/,
    );
    assert.equal(
      fs.readFileSync(path.join(workspace, '.agents/skills/harness-example/SKILL.md'), 'utf8'),
      'old',
    );
  });
});

test('removed managed file is deleted during upgrade while extra user file survives', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'old', entryBody: 'old' });
    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/obsolete.md'), 'gone soon', 'utf8');
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    installWorkspace({ workspace, assetsRoot, skillNames: ['harness-example'] });

    const personal = path.join(workspace, '.agents/skills/harness-example/personal.md');
    fs.writeFileSync(personal, 'keep me', 'utf8');
    fs.unlinkSync(path.join(assetsRoot, 'skills/harness-example/obsolete.md'));

    const { plan } = prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] });
    applyUpgrade({ workspace, planId: plan.id, assetsRoot, skillNames: ['harness-example'] });

    assert.equal(fs.existsSync(path.join(workspace, '.agents/skills/harness-example/obsolete.md')), false);
    assert.equal(fs.readFileSync(personal, 'utf8'), 'keep me');
  });
});

test('source-linked dev workspace rejects install before writing manifest', () => {
  withTempDir((tmp) => {
    const linked = path.join(tmp, 'linked');
    const target = path.join(linked, '.agents/skills');
    fs.mkdirSync(target, { recursive: true });
    fs.symlinkSync(
      path.join(REPO_ROOT, 'assets/skills', CORE_SKILL_NAMES[0]),
      path.join(target, CORE_SKILL_NAMES[0]),
      'dir',
    );
    assert.throws(
      () => installWorkspace({ workspace: linked, host: HOSTS.codex }),
      /source-linked/,
    );
    assert.equal(fs.existsSync(path.join(linked, '.agents/.harness/manifest.json')), false);

    // Doctor recognizes source-linked dev mode as healthy info.
    const report = doctorWorkspace({ workspace: linked });
    assert.equal(report.ok, true);
    assert.equal(report.installations[0].mode, 'source_linked_dev');
  });
});

test('legacy adoption requires exact match of old bundle and enables upgrades', () => {
  withTempDir((tmp) => {
    const legacy = path.join(tmp, 'legacy');
    makeFixtureBundle(legacy, { skillText: 'wrong', entryBody: 'old' });

    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(path.join(workspace, '.agents/skills/harness-example'), { recursive: true });
    fs.writeFileSync(path.join(workspace, '.agents/skills/harness-example/SKILL.md'), 'old', 'utf8');
    fs.writeFileSync(
      path.join(workspace, 'AGENTS.md'),
      `Header\n${START_MARKER}\nold\n${END_MARKER}\n`,
      'utf8',
    );

    assert.throws(
      () => adoptLegacy({ workspace, bundleRoot: legacy }),
      /does not match/,
    );
    assert.equal(fs.existsSync(path.join(workspace, '.agents/.harness/manifest.json')), false);

    fs.writeFileSync(path.join(legacy, 'assets/skills/harness-example/SKILL.md'), 'old', 'utf8');
    const adopted = adoptLegacy({ workspace, bundleRoot: legacy });
    assert.equal(adopted.status, 'adopted');
    assert.equal(adopted.files, 1);

    // Now upgrade to a newer bundle.
    const newer = path.join(tmp, 'newer');
    const newerAssets = makeFixtureBundle(newer, { skillText: 'new', entryBody: 'new' });
    const { plan } = prepareUpgrade({ workspace, assetsRoot: newerAssets, skillNames: ['harness-example'] });
    applyUpgrade({ workspace, planId: plan.id, assetsRoot: newerAssets, skillNames: ['harness-example'] });
    assert.equal(
      fs.readFileSync(path.join(workspace, '.agents/skills/harness-example/SKILL.md'), 'utf8'),
      'new',
    );
  });
});

test('supports all 4 host targets, aliases, path rewriting, and coexistence', async () => {
  assert.equal(resolveHost('agy').id, 'antigravity');
  assert.equal(resolveHost('claude').id, 'claude-code');
  assert.equal(resolveHost('.agent').id, 'agent');
  assert.equal(resolveHost('generic').id, 'agent');
  assert.throws(() => parseHostList(['codex,agent']), /conflicting hosts/);

  // 1. Codex + Claude Code coexist cleanly in the same workspace (with --with-autopilot to verify full rewriting).
  await withTempDir(async (tmp) => {
    const res = await runCliInProcess([
      'init', '--workspace', tmp, '--host', 'codex,claude-code', '--target', 'ascend', '--with-autopilot', '--json',
    ]);
    assert.equal(res.code, 0, res.stderr);
    const parsed = JSON.parse(res.stdout);
    assert.equal(parsed.length, 2);

    assert.equal(fs.readdirSync(path.join(tmp, '.agents/skills')).length, SKILL_NAMES.length);
    assert.equal(fs.readdirSync(path.join(tmp, '.claude/skills')).length, SKILL_NAMES.length);

    // Claude Code entry and skill docs rewrite managed .agents/skills/* paths to .claude/skills/*.
    const claudeMd = fs.readFileSync(path.join(tmp, 'CLAUDE.md'), 'utf8');
    assert.match(claudeMd, /\.claude\/skills\/tilelang-optimize\/SKILL\.md/);
    assert.doesNotMatch(claudeMd, /\.agents\/skills\/tilelang-optimize/);

    const claudeProfilingDoc = fs.readFileSync(
      path.join(tmp, '.claude/skills/ascend950-device-profiling/SKILL.md'),
      'utf8',
    );
    assert.match(claudeProfilingDoc, /\.claude\/skills\/ascend950-device-profiling\/scripts\/parse_mark_stamp\.py/);
    assert.doesNotMatch(claudeProfilingDoc, /\.agents\/skills\/ascend950-device-profiling\//);

    // External TileLang repo reference must NOT be rewritten.
    const claudeWorkflowDoc = fs.readFileSync(
      path.join(tmp, '.claude/skills/tilelang-ascend-generation/SKILL.md'),
      'utf8',
    );
    assert.match(claudeWorkflowDoc, /\.agents\/skills\/tilelang-ascend\/SKILL\.md/);

    // Doctor reports both installations healthy.
    const doc = await runCliInProcess(['doctor', '--workspace', tmp, '--json']);
    assert.equal(doc.code, 0, doc.stderr);
    const report = JSON.parse(doc.stdout);
    assert.equal(report.ok, true);
    assert.equal(report.installations.length, 2);
    assert.ok(report.cli && report.cli.package_root && report.cli.fingerprint);

    // Ambiguous uninstall without --host fails safely when two layouts exist.
    const ambig = await runCliInProcess(['uninstall', '--workspace', tmp]);
    assert.notEqual(ambig.code, 0);
    assert.match(ambig.stderr, /multiple local installations detected/);
  });

  // 2. Antigravity and generic .agent each install cleanly (default lean install).
  await withTempDir(async (tmp) => {
    const res = await runCliInProcess(['init', '--workspace', tmp, '--host', 'antigravity']);
    assert.equal(res.code, 0, res.stderr);
    const manifest = JSON.parse(fs.readFileSync(path.join(tmp, '.agents/.harness/manifest.json'), 'utf8'));
    assert.equal(manifest.schema, MANIFEST_SCHEMA_V2);
    assert.equal(manifest.host, 'antigravity');
    assert.equal(manifest.skills_dir, '.agents/skills');
    assert.deepEqual(manifest.targets, []);
    assert.equal(manifest.with_autopilot, false);
  });

  await withTempDir(async (tmp) => {
    const res = await runCliInProcess(['init', '--workspace', tmp, '--host', '.agent']);
    assert.equal(res.code, 0, res.stderr);
    assert.deepEqual(fs.readdirSync(path.join(tmp, '.agent/skills')).sort(), [...CORE_SKILL_NAMES].sort());
    const agentsMd = fs.readFileSync(path.join(tmp, 'AGENTS.md'), 'utf8');
    assert.match(agentsMd, /\.agent\/skills\/tilelang-optimize\/SKILL\.md/);
    const manifest = JSON.parse(fs.readFileSync(path.join(tmp, '.agent/.harness/manifest.json'), 'utf8'));
    assert.equal(manifest.host, 'agent');
    assert.equal(manifest.skills_dir, '.agent/skills');
  });
});

test('seamlessly upgrades legacy installation@1 manifest and tolerates CRLF in AGENTS.md', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp, { skillText: 'v1', entryBody: 'entry-v1' });
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(path.join(workspace, '.agents/skills/harness-example'), { recursive: true });
    fs.mkdirSync(path.join(workspace, '.agents/.harness'), { recursive: true });

    const skillPath = path.join(workspace, '.agents/skills/harness-example/SKILL.md');
    fs.writeFileSync(skillPath, 'v1', 'utf8');
    // Simulate Windows CRLF in AGENTS.md.
    fs.writeFileSync(
      path.join(workspace, 'AGENTS.md'),
      `# My Notes\r\n\r\n${START_MARKER}\r\nentry-v1\r\n${END_MARKER}\r\n`,
      'utf8',
    );
    const v1Manifest = {
      schema: MANIFEST_SCHEMA_V1,
      files: { '.agents/skills/harness-example/SKILL.md': sha256(Buffer.from('v1', 'utf8')) },
      entry_sha256: sha256(Buffer.from(`${START_MARKER}\nentry-v1\n${END_MARKER}`, 'utf8')),
    };
    fs.writeFileSync(
      path.join(workspace, '.agents/.harness/manifest.json'),
      encodeCanonicalJson(v1Manifest),
    );

    // Upgrade to v2 bundle.
    fs.writeFileSync(path.join(assetsRoot, 'skills/harness-example/SKILL.md'), 'v2', 'utf8');
    fs.writeFileSync(
      path.join(assetsRoot, 'codex/AGENTS.md'),
      `${START_MARKER}\nentry-v2\n${END_MARKER}\n`,
      'utf8',
    );

    const { plan } = prepareUpgrade({ workspace, assetsRoot, skillNames: ['harness-example'] });
    applyUpgrade({ workspace, planId: plan.id, assetsRoot, skillNames: ['harness-example'] });

    assert.equal(fs.readFileSync(skillPath, 'utf8'), 'v2');
    const updatedAgents = fs.readFileSync(path.join(workspace, 'AGENTS.md'), 'utf8');
    assert.match(updatedAgents, /# My Notes\r\n/);
    assert.match(updatedAgents, /entry-v2\r\n/);
    const upgradedManifest = JSON.parse(
      fs.readFileSync(path.join(workspace, '.agents/.harness/manifest.json'), 'utf8'),
    );
    assert.equal(upgradedManifest.schema, MANIFEST_SCHEMA_V2);
  });
});

test('uninstall removes only managed files and Harness block, preserving user data, .tilelang-harness/, and legacy .workspace/', async () => {
  await withTempDir(async (tmp) => {
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    fs.writeFileSync(path.join(workspace, 'CLAUDE.md'), '# Project Rules\nKeep this section.\n', 'utf8');
    fs.mkdirSync(path.join(workspace, '.tilelang-harness/my-op/runs/run-1'), { recursive: true });
    fs.writeFileSync(path.join(workspace, '.tilelang-harness/my-op/runs/run-1/history.jsonl'), '{"ok":true}\n', 'utf8');
    fs.mkdirSync(path.join(workspace, '.workspace/my-op'), { recursive: true });
    fs.writeFileSync(path.join(workspace, '.workspace/my-op/STATE.md'), 'active work', 'utf8');

    installWorkspace({ workspace, host: HOSTS['claude-code'] });
    const extraUserFile = path.join(workspace, '.claude/skills/tilelang-optimize/my-notes.md');
    fs.writeFileSync(extraUserFile, 'custom notes', 'utf8');

    // Dry-run makes no changes and reports .tilelang-harness/ preservation.
    const dryCli = await runCliInProcess(['uninstall', '--local', '--dir', workspace, '--host', 'claude-code', '--dry-run']);
    assert.equal(dryCli.code, 0, dryCli.stderr);
    assert.match(dryCli.stdout, /\.tilelang-harness\/ preserved\./);
    const dry = uninstallWorkspace({ workspace, host: HOSTS['claude-code'], dryRun: true });
    assert.equal(dry.status, 'dry_run');
    const manifest = JSON.parse(fs.readFileSync(path.join(workspace, '.claude/.harness/manifest.json')));
    assert.deepEqual(dry.files_to_remove.slice().sort(), Object.keys(manifest.files).sort());
    assert.equal(dry.instruction_action, 'strip_block');
    assert.equal(fs.existsSync(path.join(workspace, '.claude/.harness/manifest.json')), true);

    // Modifying a managed file blocks uninstall unless --force.
    const managedSkill = path.join(workspace, '.claude/skills/tilelang-optimize/SKILL.md');
    const originalSkill = fs.readFileSync(managedSkill);
    fs.writeFileSync(managedSkill, 'edited by user', 'utf8');
    assert.throws(
      () => uninstallWorkspace({ workspace, host: HOSTS['claude-code'] }),
      /user-modified managed file/,
    );
    fs.writeFileSync(managedSkill, originalSkill);

    // Clean uninstall via CLI succeeds and states .tilelang-harness/ preserved.
    const resCli = await runCliInProcess(['uninstall', '--local', '--dir', workspace, '--host', 'claude-code']);
    assert.equal(resCli.code, 0, resCli.stderr);
    assert.match(resCli.stdout, /\.tilelang-harness\/ preserved\./);
    assert.equal(fs.existsSync(managedSkill), false);
    assert.equal(fs.existsSync(path.join(workspace, '.claude/.harness/manifest.json')), false);
    // Preserved: extra user file, user CLAUDE.md section, .tilelang-harness/, and legacy .workspace/.
    assert.equal(fs.readFileSync(extraUserFile, 'utf8'), 'custom notes');
    assert.equal(fs.readFileSync(path.join(workspace, 'CLAUDE.md'), 'utf8'), '# Project Rules\nKeep this section.\n');
    assert.equal(
      fs.readFileSync(path.join(workspace, '.tilelang-harness/my-op/runs/run-1/history.jsonl'), 'utf8'),
      '{"ok":true}\n',
    );
    assert.equal(fs.readFileSync(path.join(workspace, '.workspace/my-op/STATE.md'), 'utf8'), 'active work');
  });

  // Uninstall deletes instruction file when it only contained the Harness block.
  withTempDir((tmp) => {
    installWorkspace({ workspace: tmp, host: HOSTS.codex });
    const res = uninstallWorkspace({ workspace: tmp, host: HOSTS.codex });
    assert.equal(res.instruction_action, 'delete');
    assert.equal(fs.existsSync(path.join(tmp, 'AGENTS.md')), false);
    assert.equal(fs.existsSync(path.join(tmp, '.agents')), false);
  });
});

test('packed npm tarball initializes, doctors, and uninstalls in an isolated directory without source repo', () => {
  withTempDir((tmp) => {
    const packDir = path.join(tmp, 'pack');
    const unpackDir = path.join(tmp, 'unpacked');
    const workspace = path.join(tmp, 'user-project');
    fs.mkdirSync(packDir);
    fs.mkdirSync(unpackDir);
    fs.mkdirSync(workspace);

    const packRes = spawnSync('npm', ['pack', '--cache', path.join(tmp, 'npm-cache'), '--pack-destination', packDir], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
    });
    assert.equal(packRes.status, 0, packRes.stderr);
    const tgzName = fs.readdirSync(packDir).find((f) => f.endsWith('.tgz'));
    assert.ok(tgzName, 'expected npm pack tarball');

    const tarRes = spawnSync('tar', ['-xzf', path.join(packDir, tgzName), '-C', unpackDir], {
      encoding: 'utf8',
    });
    assert.equal(tarRes.status, 0, tarRes.stderr);

    const contents = spawnSync('tar', ['-tzf', path.join(packDir, tgzName)], { encoding: 'utf8' });
    assert.equal(contents.status, 0, contents.stderr);
    const paths = contents.stdout.split('\n');
    for (const required of [
      'pyproject.toml', 'python/tilelang_harness/autopilot/__main__.py', 'targets/ascend/adapter.py',
      'targets/ascend/examples/gemm/example_batch_gemm.py', 'knowledge/templates/pattern-card.md',
      'docs/adding-a-target.md', 'README.md', 'README.zh-CN.md',
    ]) assert.ok(paths.includes(`package/${required}`), required);
    assert.doesNotMatch(contents.stdout, /__pycache__|\.py[co]$/m);

    const prefix = path.join(tmp, 'prefix');
    const installation = spawnSync('npm', ['install', '--global', '--offline', '--no-audit', '--no-fund',
      '--prefix', prefix, path.join(packDir, tgzName)], { cwd: workspace, encoding: 'utf8' });
    assert.equal(installation.status, 0, installation.stderr);
    const packedBin = process.platform === 'win32' ? path.join(prefix, 'tilelang-harness.cmd')
      : path.join(prefix, 'bin', 'tilelang-harness');
    const env = { ...process.env };
    delete env.PYTHONPATH;
    function offline(args, status = 0) {
      const res = spawnSync(packedBin, args, { cwd: workspace, env, encoding: 'utf8', shell: process.platform === 'win32' });
      assert.equal(res.status, status, res.stderr);
      return JSON.parse(res.stdout);
    }
    assert.ok(offline(['kb', '--query', 'roofline']).result.items.length);
    assert.ok(offline(['roofline', '--target', 'ascend', '--device', 'ascend950dt-32',
      '--ops', '100', '--bytes-moved', '40', '--duration-ms', '1']).ok);
    assert.equal(offline(['roofline', '--target', 'ascend', '--device', 'unknown-device',
      '--ops', '100', '--bytes-moved', '40', '--duration-ms', '1'], 1).ok, false);

    const packedTargets = offline(['targets', '--json']);
    assert.ok(!packedTargets.some((t) => t.name === 'cpu'));
    assert.deepEqual(packedTargets.find((t) => t.name === 'ascend').skills, ASCEND_SKILLS);
    assert.ok(packedTargets.some((t) => t.name === 'cuda' && t.status === 'placeholder'));

    offline([
      'init', '--workspace', workspace, '--host', 'claude-code', '--target', 'ascend', '--with-autopilot', '--json',
    ]);
    assert.deepEqual(
      fs.readdirSync(path.join(workspace, '.claude/skills')).sort(),
      [...ASCEND_SKILLS, 'tilelang-autopilot', 'tilelang-optimize', 'tilelang-distill'].sort(),
    );

    const native = path.join(workspace, '.claude/skills/tilelang-optimize');
    const help = spawnSync('python3', [path.join(native, 'templates/bench_template.py'), '--help'], {
      cwd: workspace, env: { ...env, PYTHONDONTWRITEBYTECODE: '1', PYTHONPATH: path.join(native, 'runtime/python') },
      encoding: 'utf8',
    });
    assert.equal(help.status, 0, help.stderr);
    assert.match(help.stdout, /--freeze/);

    const report = offline(['doctor', '--workspace', workspace, '--json']);
    assert.equal(report.ok, true);
    assert.equal(report.installations[0].host, 'claude-code');

    offline(['uninstall', '--workspace', workspace, '--json']);
    assert.equal(fs.existsSync(path.join(workspace, '.claude')), false);
  });
});

test('bin executable runs cleanly via subprocess', () => {
  assert.match(runBin(BIN_PATH, ['--version']).trim(), /^\d+\.\d+\.\d+/);
});

test('interactive menu state machine handles scope, navigation, multi-select, conflicts, and cancel', () => {
  const banner = renderBanner({ name: 'tilelang-harness', version: '0.1.0' }, { isTTY: false });
  assert.match(banner, /TileLang Harness v0\.1\.0/);
  assert.match(banner, /╭/);

  // Scope menu defaults to global and toggles to local.
  let scopeState = createScopeMenuState('global');
  assert.match(renderScopeMenu(scopeState, { isTTY: false }).join('\n'), /Global/);
  scopeState = applyScopeKey(scopeState, { name: 'down' });
  scopeState = applyScopeKey(scopeState, { name: 'return' });
  assert.equal(scopeState.done, true);
  assert.equal(scopeState.items[scopeState.cursor].id, 'local');

  // Local mode host menu rejects conflicting AGENTS.md layouts.
  let state = createHostMenuState(['codex'], 'local');
  state = applyMenuKey(state, { name: 'space', sequence: ' ' });
  state = applyMenuKey(state, { name: 'return' });
  assert.equal(state.done, false);
  assert.match(state.error, /Select at least one host/);

  state = applyMenuKey(state, { sequence: '1' });
  state = applyMenuKey(state, { sequence: '4' });
  state = applyMenuKey(state, { name: 'return' });
  assert.equal(state.done, false);
  assert.match(state.error, /conflicting hosts/);

  state = applyMenuKey(state, { sequence: '4' });
  state = applyMenuKey(state, { name: 'up' });
  state = applyMenuKey(state, { name: 'space', sequence: ' ' });
  const rendered = renderHostMenu(state, { isTTY: false }).join('\n');
  assert.match(rendered, /◉ Codex/);
  assert.match(rendered, /◉ Claude Code/);
  state = applyMenuKey(state, { name: 'return' });
  assert.equal(state.done, true);
  assert.equal(state.cancelled, false);
  assert.deepEqual([...state.selected].sort(), ['claude-code', 'codex']);

  // Global mode allows ALL 4 hosts simultaneously with zero conflicts.
  const allGlobal = validateSelection(['codex', 'antigravity', 'claude-code', 'agent'], 'global');
  assert.equal(allGlobal.valid, true);
  assert.equal(allGlobal.error, null);

  // Local mode shared-layout informational note.
  const shared = validateSelection(['codex', 'antigravity'], 'local');
  assert.equal(shared.valid, true);
  assert.match(shared.note, /share the same/);

  // Cancel via q.
  const cancelled = applyMenuKey(createHostMenuState(['codex'], 'global'), { sequence: 'q' });
  assert.equal(cancelled.done, true);
  assert.equal(cancelled.cancelled, true);
});

test('global install supports all 4 hosts simultaneously, rewrites ~/ paths, and uninstalls cleanly', async () => {
  await withTempDir(async (fakeHome) => {
    fs.mkdirSync(path.join(fakeHome, '.codex'), { recursive: true });
    fs.writeFileSync(path.join(fakeHome, '.codex/config.toml'), 'model = "o3"\n', 'utf8');

    const initRes = await runCliInProcess(
      ['init', '--global', '--host', 'codex,antigravity,claude-code,agent', '--target', 'ascend', '--with-autopilot', '--json'],
      { homeDir: fakeHome },
    );
    assert.equal(initRes.code, 0, initRes.stderr);
    const results = JSON.parse(initRes.stdout);
    assert.equal(results.length, 4);

    // All 4 global skill dirs & instruction files installed cleanly.
    assert.equal(fs.readdirSync(path.join(fakeHome, '.codex/skills')).length, SKILL_NAMES.length);
    assert.equal(fs.readdirSync(path.join(fakeHome, '.gemini/config/skills')).length, SKILL_NAMES.length);
    assert.equal(fs.readdirSync(path.join(fakeHome, '.claude/skills')).length, SKILL_NAMES.length);
    assert.equal(fs.readdirSync(path.join(fakeHome, '.agent/skills')).length, SKILL_NAMES.length);

    assert.match(
      fs.readFileSync(path.join(fakeHome, '.codex/AGENTS.md'), 'utf8'),
      /~\/\.codex\/skills\/tilelang-optimize\/SKILL\.md/,
    );
    assert.match(
      fs.readFileSync(path.join(fakeHome, '.gemini/GEMINI.md'), 'utf8'),
      /~\/\.gemini\/config\/skills\/tilelang-optimize\/SKILL\.md/,
    );
    assert.match(
      fs.readFileSync(path.join(fakeHome, '.claude/CLAUDE.md'), 'utf8'),
      /~\/\.claude\/skills\/tilelang-optimize\/SKILL\.md/,
    );
    assert.match(
      fs.readFileSync(path.join(fakeHome, '.agent/AGENTS.md'), 'utf8'),
      /~\/\.agent\/skills\/tilelang-optimize\/SKILL\.md/,
    );

    // Bundled script docs point to ~/ global skills while keeping external TileLang references untouched.
    const codexProfilingDoc = fs.readFileSync(
      path.join(fakeHome, '.codex/skills/ascend950-device-profiling/SKILL.md'),
      'utf8',
    );
    assert.match(codexProfilingDoc, /~\/\.codex\/skills\/ascend950-device-profiling\/scripts\/parse_mark_stamp\.py/);
    const codexWorkflowDoc = fs.readFileSync(
      path.join(fakeHome, '.codex/skills/tilelang-ascend-generation/SKILL.md'),
      'utf8',
    );
    assert.match(codexWorkflowDoc, /\.agents\/skills\/tilelang-ascend\/SKILL\.md/);

    // Global doctor verifies all 4 installations healthy.
    const docRes = await runCliInProcess(['doctor', '--global', '--json'], { homeDir: fakeHome });
    assert.equal(docRes.code, 0, docRes.stderr);
    const report = JSON.parse(docRes.stdout);
    assert.equal(report.ok, true);
    assert.equal(report.installations.length, 4);

    // Global uninstall removes managed files/manifest but NEVER removes ~/.codex or user config.toml.
    const unRes = await runCliInProcess(
      ['uninstall', '--global', '--host', 'codex', '--json'],
      { homeDir: fakeHome },
    );
    assert.equal(unRes.code, 0, unRes.stderr);
    assert.equal(fs.existsSync(path.join(fakeHome, '.codex/skills')), false);
    assert.equal(fs.existsSync(path.join(fakeHome, '.codex/AGENTS.md')), false);
    assert.equal(fs.readFileSync(path.join(fakeHome, '.codex/config.toml'), 'utf8'), 'model = "o3"\n');
  });
});

test('local install does not mutate .gitignore and doctor handles normal repo and linked git worktree', async () => {
  await withTempDir(async (tmp) => {
    const repo = path.join(tmp, 'main-repo');
    const worktree = path.join(tmp, 'linked-wt');
    assert.equal(spawnSync('git', ['init', '-q', repo], { encoding: 'utf8' }).status, 0);
    assert.equal(
      spawnSync(
        'git',
        ['-C', repo, '-c', 'user.name=test', '-c', 'user.email=test@example.com', 'commit', '--allow-empty', '-m', 'init', '-q'],
        { encoding: 'utf8' },
      ).status,
      0,
    );
    assert.equal(
      spawnSync('git', ['-C', repo, 'worktree', 'add', '-q', worktree, '-b', 'wt-branch'], { encoding: 'utf8' }).status,
      0,
    );
    // Confirm linked worktree has a .git file (not a directory).
    assert.equal(fs.statSync(path.join(worktree, '.git')).isFile(), true);

    const initMain = await runCliInProcess(['init', '--local', '--dir', repo, '--host', 'codex']);
    assert.equal(initMain.code, 0, initMain.stderr);
    assert.match(initMain.stdout, /\.tilelang-harness\//);
    const initWt = await runCliInProcess(['init', '--local', '--dir', worktree, '--host', 'codex']);
    assert.equal(initWt.code, 0, initWt.stderr);
    assert.equal(fs.existsSync(path.join(repo, '.gitignore')), false);
    assert.equal(fs.existsSync(path.join(worktree, '.gitignore')), false);

    // Create .tilelang-harness/ and legacy .workspace/ in both main checkout and linked worktree without ignoring them.
    fs.mkdirSync(path.join(repo, '.tilelang-harness/_adhoc/runs'), { recursive: true });
    fs.mkdirSync(path.join(worktree, '.tilelang-harness/_adhoc/runs'), { recursive: true });
    fs.mkdirSync(path.join(repo, '.workspace/demo'), { recursive: true });
    fs.mkdirSync(path.join(worktree, '.workspace/demo'), { recursive: true });

    const wtWarnDoc = await runCliInProcess(['doctor', '--local', '--dir', worktree, '--json']);
    assert.equal(wtWarnDoc.code, 0, wtWarnDoc.stderr);
    const wtWarnReport = JSON.parse(wtWarnDoc.stdout);
    assert.equal(wtWarnReport.runtime_git_ignore.is_git_repo, true);
    assert.equal(wtWarnReport.runtime_git_ignore.has_dir, true);
    assert.equal(wtWarnReport.runtime_git_ignore.ignored, false);
    assert.equal(wtWarnReport.workspace_git_ignore.is_git_repo, true);
    assert.equal(wtWarnReport.workspace_git_ignore.ignored, false);
    const excludePath = wtWarnReport.runtime_git_ignore.exclude_path;
    assert.ok(excludePath && excludePath.endsWith(path.join('info', 'exclude')));
    assert.equal(fs.realpathSync(excludePath), fs.realpathSync(path.join(repo, '.git', 'info', 'exclude')));
    assert.ok(wtWarnReport.warnings.some((w) => w.includes('.tilelang-harness/') && w.includes(excludePath)));
    assert.ok(wtWarnReport.warnings.some((w) => w.includes('.workspace/') && w.includes(excludePath)));

    // Append .tilelang-harness/ and .workspace/ to common info/exclude -> both main checkout and linked worktree are clean!
    fs.appendFileSync(excludePath, '\n.tilelang-harness/\n.workspace/\n', 'utf8');

    for (const dir of [repo, worktree]) {
      const cleanDoc = await runCliInProcess(['doctor', '--local', '--dir', dir, '--json']);
      assert.equal(cleanDoc.code, 0, cleanDoc.stderr);
      const cleanReport = JSON.parse(cleanDoc.stdout);
      assert.equal(cleanReport.runtime_git_ignore.ignored, true);
      assert.equal(cleanReport.workspace_git_ignore.ignored, true);
      assert.equal(cleanReport.warnings.some((w) => w.includes('.tilelang-harness/')), false);
      assert.equal(cleanReport.warnings.some((w) => w.includes('.workspace/')), false);
      assert.equal(fs.existsSync(path.join(dir, '.gitignore')), false);
    }
  });
});

test('interactive TTY bare wizard defaults to global scope and installs without asking workspace dir', async () => {
  await withTempDir(async (fakeHome) => {
    const stdin = new PassThrough();
    stdin.isTTY = true;
    stdin.isRaw = false;
    stdin.setRawMode = (mode) => { stdin.isRaw = mode; };

    let stdoutText = '';
    const stdout = new PassThrough();
    stdout.isTTY = true;
    stdout.on('data', (chunk) => { stdoutText += chunk.toString('utf8'); });

    let stderrText = '';
    const stderr = { isTTY: true, write: (chunk) => { stderrText += chunk; } };

    // Bare invocation `npx tilelang-harness`:
    // Step 1 (scope): Enter -> Global
    // Step 2 (hosts): down, down (Claude Code), Space (select alongside Codex), Enter
    const prefix = path.join(fakeHome, 'npm-prefix');
    const env = { ...process.env, npm_config_prefix: prefix };
    const runPromise = main([], { stdin, stdout, stderr, homeDir: fakeHome, env });
    setImmediate(() => {
      stdin.write('\r'); // confirm Global scope
      setImmediate(() => {
        stdin.write('\x1b[B'); // down -> antigravity
        stdin.write('\x1b[B'); // down -> claude-code
        stdin.write(' ');      // toggle claude-code
        stdin.write('\r');     // confirm hosts
      });
    });
    const code = await runPromise;
    assert.equal(code, 0, stderrText);
    const bin = process.platform === 'win32' ? path.join(prefix, 'tilelang-harness.cmd')
      : path.join(prefix, 'bin/tilelang-harness');
    const kb = spawnSync(bin, ['kb', '--query', 'roofline', '--no-history'], {
      cwd: fakeHome, env: { ...env, PYTHONPATH: '' }, encoding: 'utf8', shell: process.platform === 'win32',
    });
    assert.equal(kb.status, 0, kb.stderr);
    assert.ok(JSON.parse(kb.stdout).result.items.length);
    assert.match(stdoutText, /TileLang Harness/);
    assert.match(stdoutText, /Scope:.*Global/);
    assert.match(stdoutText, /Hosts:.*Codex, Claude Code/);
    assert.deepEqual(
      fs.readdirSync(path.join(fakeHome, '.codex/skills')).sort(),
      [...CORE_SKILL_NAMES].sort(),
    );
    assert.deepEqual(
      fs.readdirSync(path.join(fakeHome, '.claude/skills')).sort(),
      [...CORE_SKILL_NAMES].sort(),
    );
  });
});

test('default lean install installs only Layer 1 skills with zero Ascend or Layer 2 files', async () => {
  await withTempDir(async (tmp) => {
    const res = await runCliInProcess(['init', '--local', '--dir', tmp, '--json']);
    assert.equal(res.code, 0, res.stderr);
    const parsed = JSON.parse(res.stdout);
    assert.deepEqual(parsed.targets, []);
    assert.equal(parsed.with_autopilot, false);

    const installed = fs.readdirSync(path.join(tmp, '.agents/skills')).sort();
    assert.deepEqual(installed, ['tilelang-distill', 'tilelang-optimize']);
    assert.equal(installed.some((s) => s.includes('ascend')), false);
    assert.equal(installed.some((s) => s.startsWith('harness-')), false);

    // Doctor reports lean install healthy with no spurious upgrade warning.
    const doc = await runCliInProcess(['doctor', '--local', '--dir', tmp, '--json']);
    assert.equal(doc.code, 0, doc.stderr);
    const report = JSON.parse(doc.stdout);
    assert.equal(report.ok, true);
    assert.equal(report.installations[0].upgrade_available, false);
    assert.deepEqual(report.installations[0].targets, []);
    assert.equal(report.installations[0].with_autopilot, false);
  });
});

test('--target ascend installs core + Ascend target skills without Layer 2 autopilot', async () => {
  await withTempDir(async (tmp) => {
    const res = await runCliInProcess(['init', '--local', '--dir', tmp, '--target', 'ascend', '--json']);
    assert.equal(res.code, 0, res.stderr);
    const parsed = JSON.parse(res.stdout);
    assert.deepEqual(parsed.targets, ['ascend']);
    assert.equal(parsed.with_autopilot, false);

    const installed = fs.readdirSync(path.join(tmp, '.agents/skills')).sort();
    const expected = [...CORE_SKILL_NAMES, ...ASCEND_SKILLS].sort();
    assert.deepEqual(installed, expected);
    assert.equal(installed.some((s) => s.startsWith('harness-')), false);

    const doc = await runCliInProcess(['doctor', '--local', '--dir', tmp, '--json']);
    assert.equal(doc.code, 0, doc.stderr);
    const report = JSON.parse(doc.stdout);
    assert.equal(report.ok, true);
    assert.equal(report.installations[0].upgrade_available, false);
  });
});

test('--with-autopilot installs Layer 2 orchestration skills (and stays Ascend-free in a core-only install)', async () => {
  await withTempDir(async (tmp) => {
    const res = await runCliInProcess(['init', '--local', '--dir', tmp, '--with-autopilot', '--json']);
    assert.equal(res.code, 0, res.stderr);
    const parsed = JSON.parse(res.stdout);
    assert.deepEqual(parsed.targets, []);
    assert.equal(parsed.with_autopilot, true);

    const installed = fs.readdirSync(path.join(tmp, '.agents/skills')).sort();
    const expected = ['tilelang-autopilot', 'tilelang-distill', 'tilelang-optimize'];
    assert.deepEqual(installed, expected);
    assert.equal(installed.some((s) => s.includes('ascend')), false);

    // Upgrade can cleanly opt into --target ascend and roll back cleanly.
    const planRes = await runCliInProcess([
      'upgrade', '--plan', '--local', '--dir', tmp, '--target', 'ascend',
    ]);
    assert.equal(planRes.code, 0, planRes.stderr);
    const plan = JSON.parse(planRes.stdout);
    assert.ok(plan.changes.some((c) => c.path.includes('ascend950-simulation/SKILL.md')));

    const applyRes = await runCliInProcess([
      'upgrade', '--apply', plan.id, '--local', '--dir', tmp, '--target', 'ascend',
    ]);
    assert.equal(applyRes.code, 0, applyRes.stderr);
    assert.equal(fs.existsSync(path.join(tmp, '.agents/skills/ascend950-simulation/SKILL.md')), true);

    const rbRes = await runCliInProcess(['rollback', plan.id, '--local', '--dir', tmp]);
    assert.equal(rbRes.code, 0, rbRes.stderr);
    assert.equal(fs.existsSync(path.join(tmp, '.agents/skills/ascend950-simulation')), false);
  });
});

test('legacy cpu manifests migrate and rollback with their selected skills', () => {
  for (const targets of [[], ['ascend']]) {
    withTempDir((workspace) => {
      const installed = installWorkspace({ workspace, targets, withAutopilot: true });
      const original = JSON.parse(fs.readFileSync(installed.manifest_path));
      original.targets = ['cpu', ...targets];
      fs.writeFileSync(installed.manifest_path, JSON.stringify(original));
      const { plan } = prepareUpgrade({ workspace });
      applyUpgrade({ workspace, planId: plan.id });
      const migrated = JSON.parse(fs.readFileSync(installed.manifest_path));
      assert.deepEqual(migrated.targets, targets);
      assert.equal(migrated.with_autopilot, true);
      runTransaction({ workspace, transactionId: plan.id, rollback: true });
      assert.deepEqual(JSON.parse(fs.readFileSync(installed.manifest_path)), original);
    });
  }
});

test('target packs discover skills by SKILL.md and retain ownership after a skill is retired', () => {
  withTempDir((tmp) => {
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    const target = path.join(tmp, 'targets', 'custom');
    const skills = path.join(target, 'skills');
    for (const name of ['zeta', 'alpha', 'support']) {
      fs.mkdirSync(path.join(skills, name), { recursive: true });
    }
    fs.writeFileSync(path.join(target, 'target.json'), JSON.stringify({ name: 'custom', status: 'active' }));
    for (const name of ['zeta', 'alpha']) {
      fs.writeFileSync(path.join(skills, name, 'SKILL.md'), `.agents/skills/${name}/scripts/tool.py`);
    }
    const options = { workspace, packageRoot: tmp, assetsRoot: path.join(REPO_ROOT, 'assets'),
      host: HOSTS['claude-code'], targets: ['custom'] };
    const result = installWorkspace(options);
    assert.deepEqual(result.selected_skills, [...CORE_SKILL_NAMES, 'alpha', 'zeta']);
    const installed = path.join(workspace, '.claude/skills/zeta/SKILL.md');
    assert.equal(fs.readFileSync(installed, 'utf8'), '.claude/skills/zeta/scripts/tool.py');
    fs.rmSync(path.join(skills, 'zeta'), { recursive: true });
    const { plan } = prepareUpgrade(options);
    applyUpgrade({ ...options, planId: plan.id });
    assert.equal(fs.existsSync(installed), false);
    runTransaction({ workspace, host: options.host, transactionId: plan.id, rollback: true });
    assert.equal(fs.existsSync(installed), true);
    uninstallWorkspace({ workspace, host: options.host });
    assert.equal(fs.existsSync(installed), false);
  });
});

test('upgrading an older Ascend bundle replaces retired skills and rollback restores them', () => {
  withTempDir((tmp) => {
    const assetsRoot = makeFixtureBundle(tmp);
    const legacy = ['harness-example', 'ascend-roofline', 'tilelang-ascend-knowledge', 'ascend-mfu'];
    for (const name of legacy.slice(1)) {
      const dir = path.join(assetsRoot, 'skills', name);
      fs.mkdirSync(dir);
      fs.writeFileSync(path.join(dir, 'SKILL.md'), name);
    }
    const workspace = path.join(tmp, 'workspace');
    fs.mkdirSync(workspace);
    const result = installWorkspace({ workspace, assetsRoot, skillNames: legacy });
    const manifest = JSON.parse(fs.readFileSync(result.manifest_path, 'utf8'));
    delete manifest.skill_names; // Older manifests only recorded file ownership.
    fs.writeFileSync(result.manifest_path, JSON.stringify(manifest));
    const names = () => fs.readdirSync(result.skills_dir).sort();
    const { plan } = prepareUpgrade({ workspace });
    applyUpgrade({ workspace, planId: plan.id });
    assert.deepEqual(names(), [...CORE_SKILL_NAMES, ...ASCEND_SKILLS, 'tilelang-autopilot'].sort());
    runTransaction({ workspace, transactionId: plan.id, rollback: true });
    assert.deepEqual(names(), legacy.sort());
    uninstallWorkspace({ workspace });
    assert.equal(fs.existsSync(result.skills_dir), false);
  });
});

test('targets command lists active and placeholder targets, and placeholder init fails honestly', async () => {
  const discovered = discoverTargets();
  assert.ok(!discovered.some((t) => t.name === 'cpu'));
  assert.ok(discovered.some((t) => t.name === 'ascend' && t.status === 'active'));
  assert.ok(discovered.some((t) => t.name === 'cuda' && t.status === 'placeholder'));
  assert.ok(discovered.some((t) => t.name === 'rocm' && t.status === 'placeholder'));

  const jsonRes = await runCliInProcess(['targets', '--json']);
  assert.equal(jsonRes.code, 0, jsonRes.stderr);
  const jsonTargets = JSON.parse(jsonRes.stdout);
  assert.equal(jsonTargets.length, discovered.length);

  const humanRes = await runCliInProcess(['targets']);
  assert.equal(humanRes.code, 0, humanRes.stderr);
  assert.doesNotMatch(humanRes.stdout, /cpu\s+\[active\]/);
  assert.match(humanRes.stdout, /cuda\s+\[placeholder\]/);
  assert.match(humanRes.stdout, /rocm\s+\[placeholder\]/);

  await withTempDir(async (tmp) => {
    for (const placeholder of ['cuda', 'rocm']) {
      const fail = await runCliInProcess(['init', '--local', '--dir', tmp, '--target', placeholder]);
      assert.notEqual(fail.code, 0);
      assert.match(fail.stderr, new RegExp(`target "${placeholder}".*placeholder`, 'i'));
      assert.match(fail.stderr, /docs\/adding-a-target\.md/);
      assert.equal(fs.existsSync(path.join(tmp, '.agents')), false);
    }
  });
});

test('interactive TTY cancellation exits cleanly without writing files', async () => {
  await withTempDir(async (tmp) => {
    const stdin = new PassThrough();
    stdin.isTTY = true;
    stdin.isRaw = false;
    stdin.setRawMode = (mode) => { stdin.isRaw = mode; };
    const stdout = new PassThrough();
    stdout.isTTY = true;
    const stderr = { isTTY: true, write: () => {} };

    const prefix = path.join(tmp, 'npm-prefix');
    const runPromise = main(['setup', '--local', '--dir', tmp],
      { stdin, stdout, stderr, env: { ...process.env, npm_config_prefix: prefix } });
    setImmediate(() => {
      stdin.write('q');
    });
    const code = await runPromise;
    assert.equal(code, 130);
    assert.equal(fs.existsSync(prefix), false);
    assert.equal(fs.existsSync(path.join(tmp, '.agents')), false);
  });
});

test('non-TTY bare invocation prints help and never hangs', async () => {
  const res = await runCliInProcess([]);
  assert.equal(res.code, 0);
  assert.match(res.stdout, /Usage:/);
  assert.match(res.stdout, /Launch interactive installer/);
});

test('uninstall prunes managed runtime bytecode and preserves unrelated files', () => {
  for (const keepUserFile of [false, true]) {
    withTempDir((workspace) => {
      installWorkspace({ workspace });
      const skill = path.join(workspace, '.agents/skills/tilelang-optimize');
      const cache = path.join(skill, 'runtime/python/tilelang_harness/__pycache__');
      fs.mkdirSync(cache, { recursive: true });
      const generated = path.join(cache, '__init__.cpython-313.opt-1.pyc');
      fs.writeFileSync(generated, 'cache');
      const personal = path.join(cache, 'my_module.cpython-313.pyc');
      if (keepUserFile) fs.writeFileSync(personal, 'user module');
      const preview = uninstallWorkspace({ workspace, dryRun: true });
      assert.ok(preview.files_to_remove.some(p => p.endsWith('__init__.cpython-313.opt-1.pyc')));
      assert.ok(fs.existsSync(generated));
      uninstallWorkspace({ workspace });
      assert.ok(!fs.existsSync(generated));
      assert.equal(fs.existsSync(skill), keepUserFile);
      assert.equal(fs.existsSync(personal), keepUserFile);
    });
  }
});

test('doctor reports CLI and installed runtime version drift even with identical files', () => {
  withTempDir((workspace) => {
    installWorkspace({ workspace, packageInfo: { name: 'tilelang-harness', version: '0.0.1' } });
    const report = doctorWorkspace({ workspace, packageInfo: { name: 'tilelang-harness', version: '0.2.0' } });
    assert.ok(report.ok);
    assert.match(report.installations[0].warnings.join('\n'), /CLI version 0\.2\.0, installed skills\/runtime version 0\.0\.1/);
  });
});

test('setup reports remedies for an unwritable global prefix before installing skills', async () => {
  const { installGlobalCli } = await import('../../src/install-cli.mjs');
  withTempDir((tmp) => {
    const fakeNpm = path.join(tmp, 'npm-cli.js');
    fs.writeFileSync(fakeNpm, `
      const fs = require('node:fs'), path = require('node:path');
      const [command, ...args] = process.argv.slice(2);
      if (command === 'root') console.log(__dirname);
      else if (command === 'pack') fs.writeFileSync(path.join(args.at(-1), 'test.tgz'), '');
      else { console.error('npm error code EACCES'); process.exit(1); }
    `);
    assert.throws(() => installGlobalCli({ ...process.env, npm_execpath: fakeNpm }),
      /writable user prefix|npm config set prefix/);
  });
});
