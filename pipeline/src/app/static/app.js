'use strict';

const $ = id => document.getElementById(id);
const dialog = $('dialog');
let status = null;               // last /api/status answer
const selected = new Set();      // ticked sources
let job = null, jobLog = [], polling = false, logOpen = false, hiddenJob = null;

/* ---------- Helpers ---------- */

// Builds an element. Text is always inserted as text, never as HTML.
function h(tag, props = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith('on')) element.addEventListener(name.slice(2), value);
    else if (name in element && name !== 'list') element[name] = value;
    else element.setAttribute(name, value === true ? '' : value);
  }
  element.append(...children.flat().filter(c => c !== null && c !== undefined && c !== false));
  return element;
}
// The picture of a topic; its colour comes from data-topic on a parent (style.css).
function icon(topic) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', `/static/icons.svg#${topic}`);
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  svg.append(use);
  return svg;
}
// Sources asked for when a whole topic is updated or selected
const regular = topic => topic.sources.filter(key => !status.sources[key].occasional);
const topicOf = key => status.topics.find(t => t.sources.includes(key))?.key || 'other';
const button = (text, onclick, className = '', disabled = false) =>
  h('button', { type: 'button', className, onclick, disabled }, text);

async function api(path, body) {
  let response;
  try {
    response = await fetch(path, body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error('The control panel is not running any more. Start it again with run_lifelog.command.');
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data?.error || 'Something went wrong');
  return data;
}

function showError(error) {
  $('error').textContent = error ? error.message : '';
  $('error').hidden = !error;
  if (error) $('error').scrollIntoView({ block: 'nearest' });
}
const guarded = action => async (...args) => {
  showError(null);
  try { return await action(...args); } catch (error) { showError(error); }
};

function day(text) {
  if (!text) return null;
  const date = new Date(text.slice(0, 10) + 'T12:00:00');
  return date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' });
}
const names = keys => keys.map(k => status.topics.find(t => t.key === k).name).join(', ');
const EDIT = {
  reading: { text: 'Edit covers', card: 'edit-books' },
  podcasts: { text: 'Edit podcasts', card: 'edit-podcasts' },
  location: { text: 'Edit places', card: 'edit-places' },
};
const TYPE = { website: 'Website', phone: 'Phone app', email: 'Sent by email', api: 'Automatic', local: 'File on this Mac' };

/* ---------- Topics ---------- */

const loadStatus = guarded(async () => { status = await api('/api/status'); renderTopics(); });
const busy = () => Boolean(job && job.running);

function sourceRow(key, topicKey) {
  const source = status.sources[key];
  const shared = source.topics.filter(t => t !== topicKey && status.topics.find(x => x.key === t).sources.includes(key));
  const verb = source.type === 'api' ? 'fetched' : 'imported';
  const id = `source-${topicKey}-${key}`;
  const imported = source.type === 'local' ? '' : source.imported_at
    ? `${verb[0].toUpperCase()}${verb.slice(1)} ${day(source.imported_at)}` : `Not ${verb} from here yet`;
  return h('div', { className: 'source' },
    h('input', { type: 'checkbox', id, checked: selected.has(key), onchange: event => toggle([key], event.target.checked) }),
    h('label', { htmlFor: id }, source.name),
    h('div', { className: 'detail small muted' }, h('span', { className: 'chip' }, TYPE[source.type]), imported,
      source.occasional && ', full history, only needed now and then',
      shared.length > 0 && ` (also used by ${names(shared)})`,
      source.requested_at && h('div', { className: 'warn' }, `Export requested on ${day(source.requested_at)}`),
      source.needs_reprocessing && h('div', { className: 'warn' }, 'Your corrections are not applied yet')),
    button('Update', () => startUpdate([key], source.name), '', busy()));
}

function toggle(keys, on) {
  keys.forEach(key => on ? selected.add(key) : selected.delete(key));
  renderTopics();
}

function renderTopics() {
  if (!status) return;
  const focused = document.activeElement?.id;
  $('topics').replaceChildren(...status.topics.map(topic => {
    const all = regular(topic).every(s => selected.has(s));
    return h('article', { className: 'card topic', 'data-topic': topic.key },
      h('div', { className: 'topic-head' },
        h('label', {},
          h('input', { type: 'checkbox', id: `topic-${topic.key}`, checked: all,
            indeterminate: !all && topic.sources.some(s => selected.has(s)),
            onchange: event => toggle(event.target.checked ? regular(topic) : topic.sources, event.target.checked) }),
          icon(topic.key), h('h2', {}, topic.name)),
        h('div', { className: 'topic-date' },
          topic.data_date ? `Data up to ${day(topic.data_date)}` : 'No data yet',
          EDIT[topic.key] && h('span', {}, ' ', button(EDIT[topic.key].text, () => openTab('fixes', EDIT[topic.key].card), 'link small')),
          h('div', { className: 'small muted' },
            topic.uploaded_at ? `Uploaded ${day(topic.uploaded_at)}` : 'Never uploaded',
            topic.not_uploaded && h('span', { className: 'warn' }, ', newer version not uploaded'))),
        h('div', { className: 'actions' },
          button(regular(topic).length > 1 ? 'Update all' : 'Update', () => startUpdate(regular(topic), topic.name), 'tinted', busy()),
          button('Process only', () => run({ title: `${topic.name}: process only`, sources: regular(topic), topics: [topic.key], upload: false }), '', busy()),
          button('Upload only', () => run({ title: `${topic.name}: upload only`, sources: [], topics: [topic.key] }), '', busy()))),
      topic.sources.map(key => sourceRow(key, topic.key)));
  }),
  h('article', { className: 'card topic', 'data-topic': 'other' },
    h('div', { className: 'topic-head' }, icon('other'), h('h2', {}, 'Other'), h('span', { className: 'small muted' }, 'Not shown on the website')),
    status.other_sources.map(key => sourceRow(key, 'other'))));
  if (focused) $(focused)?.focus();

  const chosen = [...selected];
  $('selection').hidden = chosen.length === 0 || $('topics').hidden;
  $('selection').replaceChildren(
    h('span', {}, `${chosen.length} source${chosen.length === 1 ? '' : 's'} selected`),
    button('Clear', () => toggle(chosen, false)),
    button('Update selected', () => startUpdate(chosen, chosen.map(k => status.sources[k].name).join(', ')), 'primary', busy()));
}

/* ---------- Guided update ---------- */

let wizard = null;

const startUpdate = guarded(async (sources, title) => {
  const order = Object.keys(status.sources).filter(key => sources.includes(key));
  wizard = {
    title, queue: order.filter(asks), sources: new Set(order.filter(key => !asks(key))),
    imports: {}, requested: [], unticked: new Set(), rematch: false, upload: true,
  };
  dialog.replaceChildren();
  dialog.showModal();
  await nextSource();
});
const asks = key => !['api', 'local'].includes(status.sources[key].type);

// Shows a dialog page. Errors stay inside it, since the page behind is covered.
function show(title, content, buttons, source) {
  const heading = h('h2', { tabIndex: -1 }, title);
  if (source) { heading.prepend(icon(topicOf(source))); dialog.setAttribute('data-topic', topicOf(source)); }
  else dialog.removeAttribute('data-topic');
  dialog.replaceChildren(heading, ...content.filter(Boolean), h('div', { className: 'footer' }, buttons.filter(Boolean)));
  heading.focus();
}
function act(text, action, className = '') {
  const element = button(text, async () => {
    dialog.querySelector('.failure')?.remove();
    const buttons = [...dialog.querySelectorAll('button')].filter(b => !b.disabled);
    buttons.forEach(b => { b.disabled = true; });
    try { await action(); } catch (error) {
      dialog.append(h('p', { className: 'bad failure', role: 'alert' }, error.message));
    }
    buttons.forEach(b => { b.disabled = false; });
  }, className);
  return element;
}
const cancelButton = () => h('button', { type: 'button', className: 'push', onclick: () => dialog.close() }, 'Cancel');

async function nextSource() {
  const key = wizard.queue.shift();
  if (!key) return showSummary();
  const source = status.sources[key];
  if (source.type !== 'email') return getExport(key);
  show(source.name, [
    h('p', {}, `Do you already have a new ${source.name} export?`),
    h('p', { className: 'muted small' }, source.requested_at
      ? `You requested one on ${day(source.requested_at)}.` : 'It arrives by email some time after you request it.'),
  ], [
    act('Yes, I have it', () => confirmDownloaded(key), 'primary'),
    act('No, request it', () => getExport(key)),
    skipButton(key), cancelButton(),
  ], key);
}

const skipButton = key => act('Skip, use existing data', () => { wizard.sources.add(key); return nextSource(); });

// Ready-made request: every part can be edited, copied, or opened in the mail app.
function emailForm(email) {
  const field = (label, tag, value) => {
    const input = h(tag, { value, 'aria-label': label, ...(tag === 'input' ? { type: 'text' } : { rows: 11 }) });
    const copy = button('Copy', async () => {
      try { await navigator.clipboard.writeText(input.value); copy.textContent = 'Copied'; }
      catch { input.select(); copy.textContent = 'Press Cmd+C'; }
      setTimeout(() => { copy.textContent = 'Copy'; }, 2000);
    });
    return { input, row: h('div', { className: 'mail-field' }, h('div', { className: 'small muted' }, label), copy, input) };
  };
  const to = field('To', 'input', email.to), subject = field('Subject', 'input', email.subject), body = field('Message', 'textarea', email.body);
  return h('div', { className: 'box' }, to.row, subject.row, body.row,
    button('Open in my mail app', () => {
      location.href = `mailto:${encodeURIComponent(to.input.value.trim()).replace('%40', '@')}`
        + `?subject=${encodeURIComponent(subject.input.value)}&body=${encodeURIComponent(body.input.value.replace(/\n/g, '\r\n'))}`;
    }));
}

async function getExport(key) {
  const source = status.sources[key];
  const isEmail = source.type === 'email';
  const open = () => api('/api/open', { source: key });
  const intro = source.has_url ? 'The export page is open in your browser. There:'
    : source.type === 'phone' ? 'On your phone:' : 'To request your data:';
  show(source.name, [
    h('p', {}, intro), h('ol', {}, source.instructions.map(text => h('li', {}, text))),
    source.email && emailForm(source.email),
    source.note && h('p', { className: 'small muted' }, source.note),
    h('p', {}, h('strong', {}, isEmail ? 'Did you request the export?' : 'Is it done?')),
  ], [
    isEmail
      ? act('Yes, requested', async () => {
        await api('/api/requested', { source: key });
        wizard.requested.push(key);
        return nextSource();
      }, 'primary')
      : act('Done', () => checkDownloads(key), 'primary'),
    source.has_url && act('Open the link again', open),
    skipButton(key), cancelButton(),
  ], key);
  if (source.has_url) {
    try { await open(); } catch (error) { dialog.append(h('p', { className: 'bad failure' }, error.message)); }
  }
}

function confirmDownloaded(key) {
  show(status.sources[key].name, [h('p', {}, 'Download the file from the email if you have not yet. Is it in your Downloads folder?')], [
    act('Done', () => checkDownloads(key), 'primary'), skipButton(key), cancelButton(),
  ], key);
}

async function checkDownloads(key) {
  const source = status.sources[key];
  const found = await api('/api/scan', { source: key });
  const use = async () => { wizard.imports[key] = found.files; wizard.sources.add(key); return nextSource(); };
  const again = act('Check again', () => checkDownloads(key), found.is_new ? '' : 'primary');
  const file = h('div', { className: 'box' }, found.files.map(name => h('div', {}, name)),
    h('div', { className: 'small muted' }, `In Downloads since ${found.arrived}`));

  if (found.is_new) {
    show(source.name, [h('p', {}, 'Found this new export:'), file], [act('Use this', use, 'primary'), again, skipButton(key), cancelButton()], key);
  } else if (found.files.length) {
    show(source.name, [
      h('p', {}, 'The only export in Downloads is older than your last import, so it has probably been used already:'), file,
    ], [again, act('Use it anyway', use), skipButton(key), cancelButton()], key);
  } else {
    show(source.name, [
      h('p', {}, found.problem || 'No export found in Downloads.'),
      h('p', { className: 'muted' }, `Looking for ${found.looking_for}.`),
    ], [again, skipButton(key), cancelButton()], key);
  }
}

function showSummary() {
  const sources = [...wizard.sources];
  const label = key => status.sources[key].name;
  const requested = wizard.requested.length > 0 && h('p', {},
    `Waiting for the email: ${wizard.requested.map(label).join(', ')}. Click Update again once you have the file.`);
  if (!sources.length) {
    return show('Nothing to run for now', [requested], [h('button', { type: 'button', className: 'primary', onclick: () => dialog.close() }, 'Close')]);
  }
  const origin = key => wizard.imports[key] ? `new file, ${wizard.imports[key].join(', ')}`
    : status.sources[key].type === 'api' ? 'new data fetched during the run'
    : status.sources[key].type === 'local' ? 'the file as it is now' : 'existing data';
  const affected = status.topics.filter(t => sources.some(s => status.sources[s].topics.includes(t.key)));
  const check = (text, checked, onchange, topic) => h('label', { className: 'choice', 'data-topic': topic },
    h('input', { type: 'checkbox', checked, onchange: event => onchange(event.target.checked) }), topic && icon(topic), h('span', {}, text));
  const needsLocation = sources.some(s => status.sources[s].uses_location) && !wizard.sources.has('google_maps') && status.location_outdated;

  show('Ready to run', [
    h('ul', {}, sources.map(key => h('li', {}, h('strong', {}, label(key)), `: ${origin(key)}`))),
    requested,
    needsLocation && h('div', { className: 'box' },
      h('div', {}, status.location_date
        ? `Your location data stops on ${day(status.location_date)}. Times after that date may be in the wrong time zone if you travelled.`
        : 'There is no location data yet, which is needed to convert times to your time zone.'),
      act('Update Google Maps too', () => { wizard.queue.push('google_maps'); wizard.sources.add('manual_location'); return nextSource(); }, 'link')),
    affected.length > 0 && h('h3', {}, 'Topics to rebuild'),
    ...affected.map(topic => check(topic.name, !wizard.unticked.has(topic.key),
      on => on ? wizard.unticked.delete(topic.key) : wizard.unticked.add(topic.key), topic.key)),
    h('h3', {}, 'Options'),
    wizard.sources.has('goodreads') && !wizard.sources.has('kindle') &&
      check('Also match existing Kindle reading sessions with new books', wizard.rematch, on => { wizard.rematch = on; }),
    affected.length > 0 && check('Upload to Google Drive, so the website shows it', wizard.upload, on => { wizard.upload = on; }),
  ], [
    act('Run', async () => {
      await launch({
        title: wizard.title, sources, imports: wizard.imports, fetch: true,
        topics: affected.map(t => t.key).filter(key => !wizard.unticked.has(key)),
        upload: wizard.upload, rematch_kindle: wizard.rematch,
      });
      selected.clear();
      dialog.close();
    }, 'primary'),
    cancelButton(),
  ]);
}

/* ---------- Runs ---------- */

async function launch(plan) {
  await api('/api/run', plan);
  job = null; jobLog = []; hiddenJob = null; logOpen = false;
  poll();  // not awaited: it follows the run until the end
  await new Promise(resolve => setTimeout(resolve, 400));
  $('job').scrollIntoView({ behavior: 'smooth', block: 'start' });
}
const run = guarded(launch);

async function poll() {
  if (polling) return;
  polling = true;
  let failures = 0;
  for (;;) {
    try {
      const wasRunning = busy();
      const next = await api(`/api/job?since=${jobLog.length}`);
      failures = 0;
      if (next && job && next.id !== job.id) { job = null; jobLog = []; continue; }
      job = next;
      if (job) jobLog.push(...job.log);
      renderJob();
      if (wasRunning && !busy() && job && (job.error || job.steps.some(s => s.status === 'failed'))) { logOpen = true; renderJob(); }
      if (busy() !== wasRunning) { renderTopics(); if (!busy() && job) await loadStatus(); }
      if (!busy()) break;
    } catch (error) {
      if (++failures > 3) { showError(error); break; }
    }
    await new Promise(resolve => setTimeout(resolve, 800));
  }
  polling = false;
}

const STEP = {
  waiting: ['Waiting', 'muted'], running: ['Running…', ''], ok: ['Done', 'good'],
  stopped: ['Stopped', 'warn'], not_run: ['Not run', 'muted'],
  failed: ['Failed', 'bad'], skipped: ['Skipped', 'warn'], needs_input: ['Needs input', 'warn'],
};
const OUTCOME = {
  updated: ['updated with new data', 'good'], reprocessed: ['rebuilt from existing data, nothing new', 'warn'],
  uploaded: ['uploaded as it was', 'good'], partial: ['rebuilt, but one of its sources failed', 'warn'],
  needs_input: ['needs your input', 'warn'], failed: ['failed', 'bad'], cancelled: ['not finished', 'warn'],
};

function renderJob() {
  const box = $('job');
  box.hidden = !job || hiddenJob === job.id;
  if (box.hidden) return;
  const oldLog = box.querySelector('pre');
  const atEnd = !oldLog || oldLog.scrollHeight - oldLog.scrollTop - oldLog.clientHeight < 40;
  const position = oldLog?.scrollTop;
  const log = h('pre', {}, jobLog.join('\n') || 'Nothing yet');
  const stop = now => guarded(() => api('/api/job/stop', { now }));
  const needsPodcasts = job.steps.some(s => s.id === 'process:pocket_casts' && s.status === 'needs_input');

  const ended = job.steps.filter(s => !['waiting', 'running'].includes(s.status)).length;
  box.replaceChildren(h('article', { className: 'card pad' },
    h('h2', {}, job.running ? `Running: ${job.title}` : `${job.killed || job.cancelled ? 'Stopped' : 'Finished'}: ${job.title}`),
    job.running && h('progress', { max: job.steps.length || 1, value: ended, 'aria-label': 'Steps finished' }),
    job.error && h('p', { className: 'bad' }, job.error),
    job.summary && job.summary.map(line => h('p', {}, h('strong', {}, line.name), ' ',
      h('span', { className: `pill ${OUTCOME[line.outcome][1]}` }, OUTCOME[line.outcome][0]))),
    needsPodcasts && !job.running && button('Name the new podcasts', () => openTab('fixes', 'edit-podcasts'), 'primary'),
    h('ul', { className: 'steps' }, job.steps.map(step => h('li', {},
      h('span', { className: `pill ${STEP[step.status][1]}` }, STEP[step.status][0]), h('span', {}, step.name),
      h('span', { className: 'small muted' }, step.seconds ? `${Math.round(step.seconds)} s` : ''),
      step.message && h('span', { className: 'why small muted' }, step.message)))),
    h('details', { open: logOpen, ontoggle: event => { logOpen = event.target.open; } }, h('summary', {}, 'Log'), log),
    h('div', { className: 'footer' }, job.running
      ? [button(job.stopping ? 'Stopping after this step…' : 'Stop after this step', stop(false), '', job.stopping),
        button('Stop now', () => { if (confirm('Stop immediately? The file being written may be incomplete until you run this again.')) stop(true)(); })]
      : button('Close', () => { hiddenJob = job.id; renderJob(); }))));
  log.scrollTop = atEnd ? log.scrollHeight : position;
}

/* ---------- Edit names and covers ---------- */

function openTab(name, card) {
  for (const tab of ['topics', 'fixes', 'phone']) {
    $(tab).hidden = tab !== name;
    name === tab ? $(`tab-${tab}`).setAttribute('aria-current', 'page') : $(`tab-${tab}`).removeAttribute('aria-current');
  }
  renderTopics();
  window.scrollTo(0, 0);
  if (name === 'phone') loadPhone();
  if (name === 'fixes') {
    renderFixes();
    if (card) $('apply').after($(card));  // the section asked for comes first
  }
}

const saveFix = (kind, source, read, saved) => guarded(async event => {
  const element = event.target;
  await api(`/api/fix/${kind}`, read());
  saved?.();
  element.textContent = 'Saved';
  status.sources[source].needs_reprocessing = true;
  renderApply();
});

function renderApply() {
  const waiting = Object.values(status.sources).filter(s => s.needs_reprocessing);
  $('apply').hidden = !waiting.length;
  $('apply').replaceChildren(
    h('p', {}, `Saved corrections not on the website yet: ${waiting.map(s => s.name).join(', ')}.`),
    button('Apply and upload', async () => {
      await run({ title: 'Apply corrections', sources: waiting.map(s => s.key) });
      openTab('topics');
    }, 'primary', busy()));
}

function searchBox(label, results, load) {
  const input = h('input', { type: 'search', placeholder: label, 'aria-label': label });
  return h('form', { className: 'search', onsubmit: guarded(async event => {
    event.preventDefault();
    results.replaceChildren(h('p', { className: 'muted' }, 'Searching…'));
    try { await load(input.value.trim()); } catch (error) { results.replaceChildren(); throw error; }
  }) }, input, h('button', { type: 'submit' }, 'Search'));
}

const more = (shown, total) => total > shown && h('p', { className: 'small muted' }, `Showing ${shown} of ${total}. Search to find others.`);

function renderFixes() {
  const podcasts = h('div', {}), places = h('div', {}), books = h('div', {});

  const isLink = text => /^https?:/.test(text || '');
  const picture = (url, className) => h('img', { alt: '', className, src: isLink(url) ? url : undefined, referrerPolicy: 'no-referrer' });
  // Text field that also shows the picture behind the link typed in it
  const linkField = (label, image, title) => h('input', { type: 'text', placeholder: label, 'aria-label': `${label} of ${title}`,
    onchange: event => { if (isLink(event.target.value)) image.src = event.target.value; } });
  const field = (label, value = '', extra = {}) => h('input', { type: 'text', placeholder: label, 'aria-label': label, value, ...extra });

  const loadPodcasts = async search => {
    const found = await api(`/api/fix/podcasts?search=${encodeURIComponent(search)}`);
    podcasts.replaceChildren(
      h('datalist', { id: 'genres' }, found.genres.map(g => h('option', { value: g }))),
      found.pending.length ? h('h3', {}, 'New, waiting for a name') : '',
      ...found.pending.map(podcast => {
        const name = field('Podcast name'), genre = field('Genre', '', { list: 'genres' });
        return h('div', { className: 'fix podcast' },
          h('div', {}, h('span', { className: 'small muted' }, 'Episodes: '), podcast.episodes.join(' / ')), name, genre,
          button('Save', saveFix('podcasts', 'pocket_casts', () => ({ podcast_id: podcast.podcast_id, name: name.value, genre: genre.value }))));
      }),
      found.pending.length ? h('h3', {}, 'All podcasts') : '',
      found.podcasts.length ? '' : h('p', { className: 'muted' }, 'No podcast found.'),
      ...found.podcasts.map(podcast => {
        let current = podcast.podcast_name;
        const image = picture(podcast.artwork_url, 'square');
        const name = field(`Name of ${current}`, current), genre = field(`Genre of ${current}`, podcast.genre, { list: 'genres' });
        const artwork = linkField('Link to new artwork', image, current);
        return h('div', { className: 'fix edit' }, h('div', { className: 'with-cover' }, image, current), name, genre, artwork,
          button('Save', saveFix('podcasts', 'pocket_casts',
            () => ({ podcast_name: current, name: name.value, genre: genre.value, artwork_url: artwork.value }),
            () => { current = name.value.trim(); })));
      }), more(found.podcasts.length, found.total) || '');
  };

  const loadPlaces = async search => {
    const found = await api(`/api/fix/places?search=${encodeURIComponent(search)}`);
    places.replaceChildren(
      found.places.length ? '' : h('p', { className: 'muted' }, search ? 'No place found.' : 'All the places you visit often have a name.'),
      ...found.places.map(place => {
        const current = place.custom_place_name || place.place_name;
        const name = h('input', { type: 'text', placeholder: 'New name', 'aria-label': `New name for ${current || place.address}` });
        return h('div', { className: 'fix' },
          h('div', {}, h('strong', {}, current || 'No name'), h('div', { className: 'small muted' }, place.address || place.city || '',
            place.visit_count ? `. ${place.visit_count} visits, last on ${day(place.last_visit)}` : '')),
          name, button('Save', saveFix('places', 'google_maps', () => ({ coordinates: place.coordinates, name: name.value }))));
      }), more(found.places.length, found.total) || '');
  };

  const loadBooks = async search => {
    const found = await api(`/api/fix/books?search=${encodeURIComponent(search)}`);
    books.replaceChildren(
      !found.books.length ? h('p', { className: 'muted' }, 'No book found.') : '',
      ...found.books.map(book => {
        const image = picture(book.cover_url);
        const url = linkField('Link to new cover', image, book.title);
        return h('div', { className: 'fix' }, h('div', { className: 'with-cover' }, image, book.title), url,
          button('Save', saveFix('books', 'goodreads', () => ({ book_id: book.book_id, cover_url: url.value }))));
      }), more(found.books.length, found.total) || '');
  };

  places.append(h('p', { className: 'muted' }, 'Looking up the places you visit often…'));
  $('fixes').replaceChildren(
    h('article', { id: 'apply', className: 'card pad notice', hidden: true }),
    h('article', { id: 'edit-podcasts', className: 'card topic pad', 'data-topic': 'podcasts' }, h('h2', {}, icon('podcasts'), 'Podcasts'),
      h('p', { className: 'muted' }, 'Change a name, genre or artwork. Giving two podcasts the same name merges them.'),
      searchBox('Search a podcast or genre', podcasts, loadPodcasts), podcasts),
    h('article', { id: 'edit-places', className: 'card topic pad', 'data-topic': 'location' }, h('h2', {}, icon('location'), 'Places'),
      h('p', { className: 'muted' }, 'Places you visited on 3 or more days that have no name yet. Search to rename any other place.'),
      searchBox('Search a name, address or city', places, loadPlaces), places),
    h('article', { id: 'edit-books', className: 'card topic pad', 'data-topic': 'reading' }, h('h2', {}, icon('reading'), 'Book covers'),
      h('p', { className: 'muted' }, 'Books without a cover come first.'),
      searchBox('Search a book title', books, loadBooks), books));
  renderApply();
  guarded(() => loadPodcasts(''))();
  guarded(() => loadBooks(''))();
  guarded(async () => { try { await loadPlaces(''); } catch (error) { places.replaceChildren(); throw error; } })();
}

/* ---------- Phone app ---------- */

let phone = null;

const loadPhone = guarded(async () => {
  const next = await api('/api/phone');
  if (JSON.stringify(next) === JSON.stringify(phone) && $('phone').childElementCount) return;
  phone = next;
  renderPhone();
});

const moment = text => new Date(text.replace(' ', 'T')).toLocaleString('en-GB',
  { weekday: 'long', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' });
const timeLeft = hours => hours >= 48 ? `${Math.floor(hours / 24)} days left` : hours >= 1 ? `${hours} h left` : 'less than 1 h left';

function renderPhone() {
  const { expires_at: end, hours_left: hours, iphone } = phone;
  const expired = end && hours < 0;

  $('phone-alert').hidden = !(end && hours < 24);
  $('phone-alert').replaceChildren(h('article', { className: 'card pad notice' },
    h('p', {}, expired ? `The LifeLog app on your phone stopped working on ${end && moment(end)}.`
      : `The LifeLog app on your phone stops working on ${end && moment(end)}.`),
    button('Show me how to reinstall it', () => openTab('phone'), 'primary')));

  const pill = (text, kind) => h('span', { className: `pill ${kind}` }, text);
  const enoughSpace = phone.free_gb >= phone.space_needed_gb;
  const focused = document.activeElement?.id;

  $('phone').replaceChildren(
    h('article', { className: 'card topic pad', 'data-topic': 'phone' },
      h('h2', {}, icon('phone'), 'LifeLog on your iPhone'),
      !end ? h('p', {}, 'The app has not been built on this Mac yet.')
        : h('p', {}, h('strong', {}, `${expired ? 'Stopped working on' : 'Works until'} ${moment(end)}`), ' ',
          pill(expired ? 'Expired' : timeLeft(hours), expired ? 'bad' : hours < 48 ? 'warn' : 'good')),
      h('p', { className: 'small muted' }, 'With a free Apple account, an installed app only works for 7 days. ',
        expired ? 'Reinstalling gives you 7 new days.'
          : 'Reinstalling before the end date keeps that same date, so wait until it has passed, unless you want a newer version of the app.',
        end && ' The date is that of the version last built on this Mac.')),
    h('article', { className: 'card topic pad', 'data-topic': 'phone' },
      h('h2', {}, 'Reinstall the app'),
      h('ol', { className: 'guide' },
        h('li', {}, h('strong', {}, 'Connect your iPhone to this Mac with a cable and unlock it'), ' ',
          !iphone ? pill('Not connected', 'warn') : iphone.developer_mode ? pill('Connected', 'good') : pill('Developer Mode is off', 'warn'),
          h('p', { className: 'small muted' }, iphone && !iphone.developer_mode
            ? 'On the iPhone: Settings > Privacy & Security > Developer Mode, turn it on and restart the phone.'
            : 'If the phone asks whether to trust this computer, tap Trust and enter your code. This page notices the phone by itself.')),
        h('li', {}, h('strong', {}, 'Check the free space on this Mac'), ' ',
          pill(`${phone.free_gb} GB free`, enoughSpace ? 'good' : 'warn'),
          h('p', { className: 'small muted' }, enoughSpace ? 'That is enough.'
            : `A full build needs about ${phone.space_needed_gb} GB. With less it can still work if little changed since the last build.`
              + (phone.has_old_ios_files ? ' To free up space, open the folder below and delete the iOS versions your phone no longer uses. Keep the newest one.' : '')),
          !enoughSpace && phone.has_old_ios_files &&
            button('Show old iOS files', guarded(() => api('/api/phone/space', {})))),
        h('li', {}, h('strong', {}, 'Start the install'),
          h('p', { className: 'small muted' }, 'A Terminal window opens and does the rest in a few minutes. Keep the phone connected and unlocked until it says Installed. Do not delete the old app first.'),
          h('button', { type: 'button', id: 'install', className: 'primary', disabled: !iphone || !iphone.developer_mode || busy(),
            onclick: guarded(() => api('/api/phone/install', {})) }, 'Start the install')),
        h('li', {}, h('strong', {}, 'Open LifeLog on your iPhone'),
          h('p', { className: 'small muted' }, 'If it says Untrusted Developer: Settings > General > VPN & Device Management, tap your Apple ID, then Trust. The phone needs internet for this.')))),
    h('article', { className: 'card topic pad', 'data-topic': 'phone' },
      h('h2', {}, 'If it does not work'),
      h('dl', { className: 'problems' },
        h('dt', {}, 'The phone stays on Not connected'),
        h('dd', {}, 'Unlock it, unplug it and plug it in again. If that does not help, restart the phone.'),
        h('dt', {}, 'Xcode is signed out'),
        h('dd', {}, 'Open Xcode > Settings > Accounts, sign in with your Apple ID, then start the install again.'),
        h('dt', {}, 'The build fails after an iOS or Xcode update'),
        h('dd', {}, 'Open Xcode once with the phone connected, let it finish preparing the phone, then start the install again.'),
        h('dt', {}, 'Anything else'),
        h('dd', {}, 'The Terminal window shows what Xcode said and where the full log is.'))));
  if (focused === 'install') $('install').focus();
}

// Notices by itself when the phone is plugged in
setInterval(() => { if (!$('phone').hidden && !document.hidden) loadPhone(); }, 4000);

/* ---------- Start ---------- */

$('tab-phone').onclick = () => { if (status) openTab('phone'); };
loadPhone();

$('today').textContent = new Date().toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
$('tab-topics').onclick = () => openTab('topics');
$('tab-fixes').onclick = () => { if (status) openTab('fixes'); };
$('tab-topics').setAttribute('aria-current', 'page');
loadStatus().then(poll);
