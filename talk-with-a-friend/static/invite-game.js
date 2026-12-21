'use strict';
(() => {
  const get = id => document.getElementById(id);
  const modes = [get('game-same'), get('game-link')];
  const local = get('game-local'), remote = get('game-remote');
  const actions = get('game-remote-actions'), phase = get('game-remote-phase');
  const title = get('game-remote-title'), status = get('game-remote-status');
  if (!actions) return;
  const slot = 'talk-friend-link-game-v1';
  const fragment = /^#game=([\w-]{16})\.([\w-]{43})$/.exec(location.hash);
  const invitation = fragment ? {id:fragment[1], code:fragment[2]} : null;
  if (invitation) history.replaceState(null, '', location.pathname + location.search + '#together');

  let room = null, view = null, mode = null, busy = false, signature = '', message = '';
  let poll = null, polling = null, lastPollFailed = false;
  try {
    const saved = JSON.parse(sessionStorage.getItem(slot));
    if (saved && /^[\w-]{16}$/.test(saved.id) && /^[\w-]{43}$/.test(saved.token))
      room = saved;
  } catch { /* Browser storage may be unavailable. The current tab still works. */ }

  function remember() {
    try {
      if (room) sessionStorage.setItem(slot, JSON.stringify(room));
      else sessionStorage.removeItem(slot);
    } catch { /* Keep this run in memory only. */ }
  }

  function setMode(name) {
    mode = name;
    local.hidden = name !== 'local';
    remote.hidden = name !== 'remote';
    modes[0].setAttribute('aria-pressed', String(name === 'local'));
    modes[1].setAttribute('aria-pressed', String(name === 'remote'));
  }

  function addButton(label, run) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.onclick = run;
    actions.append(button);
    return button;
  }

  function note(text) {
    message = text;
    status.textContent = text;
  }

  function reset(text) {
    room = view = null; remember();
    clearTimeout(poll);
    signature = '';
    draw();
    note(text || '');
  }

  async function api(path = '', method = 'GET', body, token = room?.token) {
    const headers = {};
    if (token) headers.Authorization = 'Bearer ' + token;
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const response = await fetch('/api/games' + path, {
      method, headers, body:body === undefined ? undefined : JSON.stringify(body),
      credentials:'omit', cache:'no-store', signal:AbortSignal.timeout(6500),
    });
    if (!response.ok) {
      const error = new Error((await response.json().catch(() => ({}))).detail || 'The game is unavailable.');
      error.status = response.status;
      throw error;
    }
    return response.json();
  }

  function draw() {
    if (mode !== 'remote') return;
    const next = JSON.stringify([room?.id, !!room?.code, view]);
    if (signature === next) return;
    signature = next;
    actions.replaceChildren();
    if (!room) {
      phase.textContent = 'PRIVATE GAME';
      title.textContent = 'Play from two phones';
      addButton('Create a private game', () => change(async () => {
        const response = await api('', 'POST');
        room = {id:response.gameId, token:response.token, code:response.code};
        remember();
        view = response.state;
      }));
      return;
    }
    if (!view) {
      phase.textContent = 'PRIVATE GAME';
      title.textContent = 'Reconnecting…';
      return;
    }
    phase.textContent = 'ROUND ' + (view.round + 1) + ' OF ' + view.roundCount;
    if (!view.joined) {
      title.textContent = 'Waiting for your friend';
      if (room.code) {
        const link = location.origin + '/#game=' + room.id + '.' + room.code;
        const field = document.createElement('input');
        field.value = link;
        field.readOnly = true;
        field.setAttribute('aria-label', 'Private game invite link');
        actions.append(field);
        addButton('Copy invite link', async () => {
          try { await navigator.clipboard.writeText(link); note('Link copied. Send it to the player you know.'); }
          catch { field.focus(); field.select(); note('Copy the selected link and send it to your friend.'); }
        });
      }
    } else if (view.reveal) {
      title.textContent = view.reveal.host === view.reveal.guest ? 'You matched!' : 'Two different picks';
      const choices = document.createElement('dl');
      for (const [role, answer] of Object.entries({host:view.reveal.host, guest:view.reveal.guest})) {
        const term = document.createElement('dt'), value = document.createElement('dd');
        term.textContent = role === view.role ? 'You' : 'Friend';
        value.textContent = answer;
        choices.append(term, value);
      }
      const cue = document.createElement('p');
      cue.textContent = view.reveal.followup;
      actions.append(choices, cue);
      if (view.round + 1 < view.roundCount && view.role === 'host')
        addButton('Next round', () => change(async () => {
          view = await api('/' + room.id + '/next', 'POST', {round:view.round});
        }));
      else if (view.round + 1 < view.roundCount)
        phase.textContent += ' · HOST STARTS NEXT ROUND';
      else phase.textContent += ' · LAST ROUND';
    } else if (view.answered) {
      title.textContent = 'Your answer is locked';
      const wait = document.createElement('p');
      wait.textContent = 'You’ll see both answers when your friend picks.';
      actions.append(wait);
    } else {
      title.textContent = view.question;
      view.choices.forEach((answer, index) => addButton(answer, () => change(async () => {
        view = await api('/' + room.id + '/answer', 'POST', {round:view.round, choice:index});
      })));
    }
    addButton('End game for both', () => change(async () => {
      await api('/' + room.id, 'DELETE');
      reset('Game ended for both players.');
    }));
  }

  function queue() {
    clearTimeout(poll);
    if (room) poll = setTimeout(refresh, document.hidden ? 5000 : 1800);
  }

  async function refresh() {
    if (!room || busy || polling) { queue(); return; }
    const target = room;
    polling = api('/' + target.id);
    try {
      const latest = await polling;
      if (room !== target || busy) return;
      view = latest;
      if (view.joined && room.code) { delete room.code; remember(); }
      draw();
      if (lastPollFailed) { lastPollFailed = false; note(''); }
    } catch (error) {
      if (room !== target || busy) return;
      if (error.status === 404) reset('This game has ended or expired. Create a new link to play again.');
      else { note('Connection interrupted. Retrying…'); lastPollFailed = true; }
    } finally { polling = null; queue(); }
  }

  async function change(work) {
    if (busy) { note('Still connecting. Try again in a moment.'); return; }
    busy = true;
    clearTimeout(poll);
    const oldButtons = Array.from(actions.querySelectorAll('button'));
    oldButtons.forEach(button => {button.disabled = true;});
    note('');
    try {
      // A poll started before the click cannot overwrite the mutation result.
      if (polling) await polling.catch(() => {});
      clearTimeout(poll);
      await work();
      draw();
      if (mode === 'remote') title.focus({preventScroll:true});
    } catch (error) {
      if (error.status === 404 && room) reset('This game has ended or expired.');
      else if (error.status) note(error.message);
      else note('Couldn’t reach the game. Check your connection and try again.');
    } finally {
      oldButtons.forEach(button => {button.disabled = false;});
      busy = false; queue();
    }
  }

  modes[0].onclick = () => {
    setMode('local');
    get('pair-buttons')?.querySelector('button')?.focus({preventScroll:true});
  };
  modes[1].onclick = () => {
    setMode('remote'); draw();
    note(message);
    if (room && !view) refresh();
  };
  if (invitation) {
    setMode('remote');
    if (room && room.id !== invitation.id) {
      title.textContent = 'A friend invited you';
      phase.textContent = 'PRIVATE GAME';
      addButton('Keep my current game', () => {draw(); refresh();});
      addButton('Join the new game', () => change(async () => {
        const next = await api('/' + invitation.id + '/join', 'POST', {code:invitation.code}, '');
        room = {id:next.gameId, token:next.token}; remember(); view = next.state;
      }));
    } else if (room) {
      draw(); refresh();
    } else {
      draw();
      change(async () => {
        const next = await api('/' + invitation.id + '/join', 'POST', {code:invitation.code}, '');
        room = {id:next.gameId, token:next.token}; remember(); view = next.state;
      });
    }
    document.getElementById('together').scrollIntoView({block:'start'});
  } else if (room) {
    setMode('remote'); draw(); refresh();
  }
})();
