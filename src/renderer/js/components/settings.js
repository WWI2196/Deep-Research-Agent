// ── Settings page ────────────────────────────────────────────────

const PROVIDER_LABELS = {
  gemini: 'Google Gemini', openai: 'OpenAI', openrouter: 'OpenRouter',
  anthropic: 'Anthropic', deepseek: 'DeepSeek',
};

const ROLE_LABELS = {
  planner: 'Plan the research', splitter: 'Split into subtasks', subagent: 'Search and write subtasks',
  evaluator: 'Score sources', reflection: 'Judge the results', coordinator: 'Write the final report',
};

let _settingsConfig = null;

function providerOptions(providers, selected) {
  return providers.map(p => `
    <option value="${escapeHtml(p.name)}" ${p.name === selected ? 'selected' : ''}>
      ${escapeHtml(PROVIDER_LABELS[p.name] || p.name)}
    </option>`).join('');
}

// Fill a <datalist> with the provider's live model list. Returns the result for messages.
async function loadModelOptions(provider, listId) {
  const list = document.getElementById(listId);
  if (!list) return { models: [], error: '' };
  list.innerHTML = '';
  const result = await fetchModels(provider).catch(e => ({ models: [], error: e.message }));
  list.innerHTML = result.models.map(m => `<option value="${escapeHtml(m)}"></option>`).join('');
  return result;
}

async function initSettingsPage() {
  const container = document.getElementById('settings-form');
  try {
    const cfg = await fetchConfig();
    _settingsConfig = cfg;
    // A server of the user's own, such as Ollama, is always offered
    const providers = cfg.providers.some(p => p.name === 'custom')
      ? cfg.providers
      : [...cfg.providers, { name: 'custom', base_url: '', api_key: '', default_model: '' }];
    cfg.providers = providers;

    container.innerHTML = `
      <div class="settings-section">
        <h3>Model</h3>
        <div class="settings-row">
          <label for="s-provider">Provider</label>
          <select id="s-provider">${providerOptions(providers, cfg.provider)}</select>
        </div>
        <div class="settings-row">
          <label for="s-api-key">API Key</label>
          <input id="s-api-key" type="password" autocomplete="off" placeholder="Paste your key">
        </div>
        <div class="settings-row">
          <label for="s-base-url">Base URL</label>
          <input id="s-base-url" type="text" placeholder="http://127.0.0.1:11434/v1">
        </div>
        <div class="settings-row">
          <label for="s-default-model">Default Model</label>
          <input id="s-default-model" type="text" list="s-models" placeholder="Pick or type any model">
          <datalist id="s-models"></datalist>
        </div>
        <div id="s-models-status" class="settings-hint"></div>
      </div>
      <details class="settings-section" ${Object.keys(cfg.roles).length ? 'open' : ''}>
        <summary>Models per step (optional)</summary>
        <div class="settings-hint">Leave empty to use the default model. A cheaper model works well for scoring sources.</div>
        ${Object.entries(ROLE_LABELS).map(([role, label]) => `
          <div class="settings-row settings-role" data-role="${role}">
            <label>${label}</label>
            <select aria-label="Provider: ${label}">
              <option value="">Default provider</option>
              ${providerOptions(providers.filter(p => p.base_url), cfg.roles[role]?.provider)}
            </select>
            <input type="text" list="s-models-${role}" aria-label="Model: ${label}"
              value="${escapeHtml(cfg.roles[role]?.model || '')}" placeholder="Default model">
            <datalist id="s-models-${role}"></datalist>
          </div>`).join('')}
      </details>
      <div class="settings-section">
        <h3>Research Defaults</h3>
        <div class="settings-row">
          <label for="s-quality-threshold">Quality Threshold</label>
          <input id="s-quality-threshold" type="number" min="0" max="1" step="0.05" value="${cfg.quality_threshold ?? ''}" placeholder="Set by research depth">
        </div>
      </div>
      <button class="btn-primary" onclick="saveSettings()" style="align-self:flex-start">Save Settings</button>
      <div id="settings-msg" style="font-size:12px;margin-top:4px"></div>
    `;

    document.getElementById('s-provider').addEventListener('change', showProvider);
    // A saved key belongs to its address, so a new address needs its own
    document.getElementById('s-base-url').addEventListener('change', () => {
      const key = document.getElementById('s-api-key');
      if (key.value.includes('****')) key.value = '';
    });
    container.querySelectorAll('.settings-role').forEach(row => {
      const load = () => loadModelOptions(
        row.querySelector('select').value || cfg.provider, `s-models-${row.dataset.role}`,
      );
      row.querySelector('select').addEventListener('change', () => {
        row.querySelector('input').value = '';
        load();
      });
      row.querySelector('input').addEventListener('focus', load, { once: true });
    });
    await showProvider();
  } catch {
    container.innerHTML = '<p style="color:var(--red)">Failed to load settings. Is the backend running?</p>';
  }
}

// Show the stored values of the selected provider and list its models
async function showProvider() {
  const cfg = _settingsConfig;
  const name = document.getElementById('s-provider').value;
  const provider = cfg.providers.find(p => p.name === name);
  document.getElementById('s-api-key').value = provider.api_key;
  document.getElementById('s-base-url').value = provider.base_url;
  document.getElementById('s-default-model').value =
    name === cfg.provider ? cfg.default_model : provider.default_model;

  const status = document.getElementById('s-models-status');
  if (!provider.api_key && provider.is_preset) {
    document.getElementById('s-models').innerHTML = '';
    status.textContent = 'Add your API key and save to see the models you can use.';
    return;
  }
  if (!provider.base_url) {
    document.getElementById('s-models').innerHTML = '';
    status.textContent = 'Enter the address of any OpenAI-compatible server, then save.';
    return;
  }
  status.textContent = 'Loading models...';
  const { models, error } = await loadModelOptions(name, 's-models');
  if (document.getElementById('s-provider')?.value !== name) return; // changed meanwhile
  status.textContent = error
    ? `Could not list models: ${error} You can still type a model name.`
    : `${models.length} models available. Click the field to pick one, or type a name.`;
}

async function saveSettings() {
  // An empty field goes back to the threshold of the chosen research depth
  const threshold = document.getElementById('s-quality-threshold').value;
  const roles = {};
  document.querySelectorAll('.settings-role').forEach(row => {
    roles[row.dataset.role] = {
      provider: row.querySelector('select').value,
      model: row.querySelector('input').value.trim(),
    };
  });

  let message;
  try {
    await saveConfig({
      provider: document.getElementById('s-provider').value,
      base_url: document.getElementById('s-base-url').value.trim(),
      api_key: document.getElementById('s-api-key').value.trim(),
      default_model: document.getElementById('s-default-model').value.trim(),
      quality_threshold: threshold === '' ? null : parseFloat(threshold),
      roles,
    });
    await initSettingsPage();
    message = '<span style="color:var(--green)">Settings saved.</span>';
  } catch (e) {
    message = `<span style="color:var(--red)">Failed to save: ${escapeHtml(e.message)}</span>`;
  }
  document.getElementById('settings-msg').innerHTML = message;
}

window.saveSettings = saveSettings;
