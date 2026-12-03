import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export const CORE_SKILL_NAMES = Object.freeze([
  'tilelang-optimize',
  'tilelang-distill',
]);

export const AUTOPILOT_SKILL_NAMES = Object.freeze([
  'tilelang-autopilot',
]);

function discoverSkills(skillsDir) {
  if (!fs.existsSync(skillsDir)) return [];
  return fs.readdirSync(skillsDir, { withFileTypes: true })
    .filter((entry) => entry.isDirectory()
      && fs.statSync(path.join(skillsDir, entry.name, 'SKILL.md'), { throwIfNoEntry: false })?.isFile())
    .map((entry) => entry.name)
    .sort();
}

function discoverPacks(packageRoot) {
  const byName = new Map();
  const targetsDir = path.join(packageRoot, 'targets');

  if (fs.existsSync(targetsDir) && fs.statSync(targetsDir).isDirectory()) {
    const entries = fs.readdirSync(targetsDir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && !entry.name.startsWith('_'))
      .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));

    for (const entry of entries) {
      const manifestPath = path.join(targetsDir, entry.name, 'target.json');
      if (!fs.existsSync(manifestPath)) {
        continue;
      }
      const raw = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
      if (!raw || typeof raw.name !== 'string' || !raw.name.trim()) {
        continue;
      }
      const name = raw.name.trim().toLowerCase();
      const relativeSkills = raw.skills_dir ?? 'skills';
      if (typeof relativeSkills !== 'string' || !relativeSkills || path.isAbsolute(relativeSkills)
          || relativeSkills.split(/[\\/]/).includes('..')) {
        throw new Error(`invalid skills_dir in ${manifestPath}`);
      }
      const skillsDir = path.join(targetsDir, entry.name, relativeSkills);
      const status = raw.status === 'active' ? 'active' : 'placeholder';
      byName.set(name, {
        name,
        display_name: typeof raw.display_name === 'string' && raw.display_name.trim()
          ? raw.display_name.trim()
          : name,
        status,
        capabilities: Array.isArray(raw.capabilities) ? [...raw.capabilities] : [],
        description: typeof raw.description === 'string' ? raw.description : '',
        skillsDir,
        skills: discoverSkills(skillsDir),
      });
    }
  }

  return [...byName.values()].sort((a, b) => {
    if (a.status !== b.status) {
      return a.status === 'active' ? -1 : 1;
    }
    return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
  });
}

export function discoverTargets({ packageRoot = PACKAGE_ROOT } = {}) {
  return discoverPacks(packageRoot).map(({ skillsDir, ...info }) => info);
}

// Keep the public inventory exports in sync with the installed target packs.
export const TARGET_SKILL_MAP = Object.freeze(Object.fromEntries(
  discoverTargets().map(({ name, skills }) => [name, Object.freeze(skills)]),
));
export const ALL_SKILL_NAMES = Object.freeze([
  ...new Set([...CORE_SKILL_NAMES, ...Object.values(TARGET_SKILL_MAP).flat(), ...AUTOPILOT_SKILL_NAMES]),
]);

export function parseTargetList(values, options) {
  return selectTargets(values, discoverTargets(options));
}

function selectTargets(values, discovered) {
  const byName = new Map(discovered.map((t) => [t.name, t]));
  const activeNames = discovered.filter((t) => t.status === 'active').map((t) => t.name);
  const placeholderNames = discovered.filter((t) => t.status === 'placeholder').map((t) => t.name);

  const tokens = [];
  const rawValues = Array.isArray(values) ? values : (values ? [values] : []);
  for (const value of rawValues) {
    for (const part of String(value).split(',')) {
      const trimmed = part.trim().toLowerCase();
      if (trimmed) tokens.push(trimmed);
    }
  }
  const requested = [...new Set(tokens)];

  for (const name of requested) {
    const info = byName.get(name);
    if (!info) {
      const placeholderHint = placeholderNames.length > 0
        ? `; placeholders: ${placeholderNames.join(', ')}`
        : '';
      throw new Error(
        `unknown target "${name}" (active targets: ${activeNames.join(', ')}${placeholderHint})`,
      );
    }
    if (info.status === 'placeholder') {
      throw new Error(
        `target "${info.name}" (${info.display_name}) is a placeholder with no active adapter yet. `
        + `Active targets: ${activeNames.join(', ')}. `
        + 'See docs/adding-a-target.md to contribute a target pack.',
      );
    }
  }

  return requested;
}

export function resolveSkillNames({
  targets = [],
  withAutopilot = false,
  packageRoot = PACKAGE_ROOT,
  assetsRoot = path.join(packageRoot, 'assets'),
} = {}) {
  const discovered = discoverPacks(packageRoot);
  const resolvedTargets = selectTargets(targets, discovered);
  const genericRoot = path.join(assetsRoot, 'skills');
  const skillRoots = new Map(CORE_SKILL_NAMES.map((name) => [name, genericRoot]));
  for (const target of resolvedTargets) {
    const pack = discovered.find((entry) => entry.name === target);
    for (const name of pack.skills) {
      if (skillRoots.has(name) || AUTOPILOT_SKILL_NAMES.includes(name)) {
        throw new Error(`conflicting bundled skill "${name}" in target "${target}"`);
      }
      skillRoots.set(name, pack.skillsDir);
    }
  }
  if (withAutopilot) {
    for (const name of AUTOPILOT_SKILL_NAMES) skillRoots.set(name, genericRoot);
  }
  return {
    targets: resolvedTargets,
    withAutopilot: Boolean(withAutopilot),
    skillNames: [...skillRoots.keys()],
    skillRoots,
  };
}

export function inferSelectionFromManifest(manifestData) {
  if (manifestData && Array.isArray(manifestData.targets)) {
    return {
      targets: manifestData.targets.filter((name) => name !== 'cpu'),
      withAutopilot: Boolean(manifestData.with_autopilot),
    };
  }
  const filePaths = manifestData && manifestData.files ? Object.keys(manifestData.files) : [];
  const hasAutopilot = filePaths.some((p) => p.includes('/harness-') || p.includes('/tilelang-autopilot/'));
  const hasAscend = filePaths.some(
    (p) => p.includes('/ascend') || p.includes('/tilelang-ascend-'),
  );
  return {
    targets: hasAscend ? ['ascend'] : [],
    withAutopilot: hasAutopilot,
  };
}
