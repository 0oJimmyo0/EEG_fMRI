#!/usr/bin/env python3
"""Interactive wrapper for DSH headless. No third-party Python packages."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time

MODELS = {'flash': 'deepseek-flash', 'pro': 'deepseek-v4-pro'}
EFFORTS = ('off', 'low', 'high', 'max')
HOME = Path(os.environ.get('DSH_HOME') or str(Path.home() / '.dsh'))
INDEX = HOME / 'chat-selections'

# DSH Headless overlay IDs from its composed profile; see DSH-SUBAGENTS.md.
DELEGATION_PLUGINS = ('tool-subagent', 'tool-subagent-fork', 'tool-subagent-control',
                      'tool-agent-team', 'tool-workflow', 'workflow-ptc',
                      'subagent-spawn-in-process', 'subagent-fork-in-process')

def selection_patch(model, effort):
    model_patch = ('- id: agent-default-model\n  config:\n    provider: deepseek-official\n'
                   '    model: '+MODELS[model]+'\n    reasoningEffort: '+effort+'\n')
    return model_patch + ''.join('- id: '+name+'\n  disabled: true\n' for name in DELEGATION_PLUGINS)


def clock(n):
    n = max(0, int(n)); h, n = divmod(n, 3600); m, s = divmod(n, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'

def out(*args):
    print(*args, flush=True)

def brief(value, limit=180):
    return ' '.join(''.join(c if c.isprintable() else ' ' for c in str(value)).split())[:limit]

def git_read(*args, cwd=None):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    return subprocess.run(['git', '--no-pager', *args], cwd=cwd, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          check=True, timeout=15).stdout

def git_snapshot(cwd):
    """Best-effort net worktree tracking; do not walk ignored research data."""
    try:
        root = os.fsdecode(git_read('rev-parse', '--show-toplevel', cwd=cwd).rstrip(b'\n'))
        head = git_read('rev-parse', 'HEAD', cwd=root).strip().decode()
        raw = git_read('status', '--porcelain=v1', '-z', '--no-renames',
                       '--untracked-files=all', cwd=root)
        entries = [x for x in raw.split(b'\0') if x]
        if len(entries) > 500:
            return None, 'More than 500 dirty paths; use Git directly.'
        state = {}
        budget = 16 * 1024 * 1024
        for entry in entries:
            name = os.fsdecode(entry[3:]); p = Path(root) / name
            signature = None
            try:
                st = p.lstat()
                signature = (st.st_size, st.st_mtime_ns, st.st_mode)
                if p.is_symlink():
                    signature = ('symlink', os.readlink(p))
                elif p.is_file() and st.st_size <= min(1024*1024, budget):
                    data = p.read_bytes(); budget -= len(data)
                    signature = ('sha256', hashlib.sha256(data).hexdigest(), st.st_mode)
            except OSError:
                pass
            state[name] = (entry[:2], signature)
        staged = git_read('diff', '--cached', '--raw', '-z', '--no-abbrev',
                          '--no-renames', 'HEAD', cwd=root)
        return (root, head, state, staged), None
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return None, brief(exc)

def change_report(before, cwd):
    old, issue = before
    new, issue2 = git_snapshot(cwd)
    if old is None or new is None or old[0] != new[0]:
        return ['Git comparison unavailable: ' + (issue or issue2 or 'worktree changed')]
    root, head, a, staged_a = old
    _, new_head, b, staged_b = new
    names = sorted(set(a) | set(b))
    lines = []
    for name in names:
        if a.get(name) == b.get(name):
            continue
        label = 'newly dirty' if name not in a else 'now clean' if name not in b else 'changed'
        lines.append(f'{label}: {brief(name, 300)}')
    if staged_a != staged_b:
        lines.append('Git index changed (inspect /diff).')
    if head != new_head:
        lines.append(f'HEAD changed: {head[:10]} -> {new_head[:10]}')
        try:
            for name in git_read('diff', '--name-status', '--no-renames',
                                 head, new_head, cwd=root).decode(errors='replace').splitlines():
                lines.append('commit delta: ' + brief(name, 300))
        except (OSError, subprocess.SubprocessError):
            lines.append('Commit delta unavailable.')
    return lines or ['No net Git-visible changes detected.']

def show_changes(lines):
    out('[Changes] Net Git-visible changes since prompt submission (not attribution):')
    for line in lines[:40]:
        out('  ' + line)
    if len(lines) > 40: out(f'  ... {len(lines)-40} more; use /changes')

def show_diff(cwd):
    try:
        root = os.fsdecode(git_read('rev-parse', '--show-toplevel', cwd=cwd).rstrip(b'\n'))
        out('[Diff] All current tracked changes against HEAD, including pre-existing edits:')
        out(git_read('diff', '--no-ext-diff', '--no-textconv', 'HEAD', '--', cwd=root).decode(errors='replace'))
        out('[Untracked files]')
        for name in git_read('ls-files', '--others', '--exclude-standard', '-z', cwd=root).split(b'\0'):
            if name: out('  ' + brief(os.fsdecode(name), 300))
    except (OSError, subprocess.SubprocessError) as exc: out('[Git unavailable]', brief(exc))

def tool_label(tool, args):
    if not isinstance(args, dict): args = {}
    desc = args.get('description')
    target = next((args[k] for k in ('file_path', 'path', 'filePath', 'filename')
                   if isinstance(args.get(k), str)), '')
    verbs = {'read': 'Reading', 'write': 'Writing', 'edit': 'Editing',
             'bash': 'Running command', 'grep': 'Searching', 'glob': 'Finding files',
             'todo_write': 'Updating plan', 'apply_patch': 'Applying patch'}
    label = verbs.get(tool, tool)
    if target: label += ' ' + target
    if isinstance(desc, str) and desc: label += ': ' + desc
    return brief(label)

def record_path(sid):
    return INDEX / (hashlib.sha256(sid.encode()).hexdigest() + '.json')

def load(sid):
    if not sid: return {}
    try:
        obj = json.loads(record_path(sid).read_text())
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}

def save(sid, model, effort, cwd):
    INDEX.mkdir(mode=0o700, parents=True, exist_ok=True)
    obj = dict(session_id=sid, model=model, effort=effort, cwd=cwd, updated=time.time())
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=INDEX, delete=False) as f:
        name = f.name
        json.dump(obj, f)
    try: os.replace(name, record_path(sid))
    finally: Path(name).unlink(missing_ok=True)

def list_sessions():
    found = {}
    for p in INDEX.glob('*.json'):
        try:
            item = json.loads(p.read_text())
            sid = item.get('session_id')
            if sid: found[sid] = (item.get('updated', 0), item.get('cwd', '?'), f"{item.get('model', '?')}/{item.get('effort', '?')}")
        except (OSError, ValueError, AttributeError): pass
    # Best-effort discovery of older native sessions; their cwd may not be known.
    root = HOME / 'sessions'
    if root.is_dir():
        for p in root.rglob('session-*'):
            if p.is_dir() and p.name not in found:
                try: found[p.name] = (p.stat().st_mtime, str(p.parent), 'native/unindexed')
                except OSError: pass
    if not found: out('No indexed or discoverable sessions.'); return
    for sid, (stamp, cwd, sel) in sorted(found.items(), key=lambda x: x[1][0], reverse=True):
        out(time.strftime('%Y-%m-%d %H:%M', time.localtime(stamp)), sid, sel, cwd)

def run_turn(prompt, sid, model, effort, opened, cwd, permission, heartbeat=5, verbose=False, activity=None):
    started = time.monotonic(); latest = (started, 'Starting DSH'); stop = threading.Event()
    final = None; proc = None
    step = '?'; calls = Counter(); results = Counter(); lock = threading.Lock()
    pending = {}; todos = []; last_plan = None; last_text = ''
    if activity is None: activity = {}
    activity['plan'] = []
    before = git_snapshot(cwd)
    def plan_lines():
        icons = {'pending': '[ ]', 'in_progress': '[>]', 'completed': '[x]'}
        return [icons[t['status']] + ' ' + brief(t['content'], 220) for t in todos]
    def finish_changes():
        activity['changes'] = change_report(before, cwd)
        show_changes(activity['changes'])
    def summary():
        with lock:
            active = [brief(t['content']) for t in todos if t['status'] == 'in_progress']
            doing = [v[1] for v in pending.values() if v[0] != 'todo_write']
            done = sum(t['status'] == 'completed' for t in todos)
            plan = f'Plan {done}/{len(todos)} | ' if todos else ''
            task = '; '.join(active[:2]) or 'No active plan item reported'
            action = '; '.join(doing[:2]) or 'Awaiting next agent event'
            return f'{plan}{task} | {action}'
    def monitor():
        while not stop.wait(heartbeat):
            now = time.monotonic(); stamp, phase = latest
            out(f'[Pending] Turn {clock(now-started)} | Session {clock(now-opened)} | Last event {clock(now-stamp)} ago | {model.upper()}/{effort.upper()} | {phase}' if verbose else f'[Working] Turn {clock(now-started)} | Session {clock(now-opened)} | {summary()} | Last event {clock(now-stamp)} ago | {model.upper()}/{effort.upper()}')
    with tempfile.TemporaryDirectory(prefix='dsh-chat-') as tmp:
        patch = Path(tmp) / 'selection.yml'
        patch.write_text(selection_patch(model, effort), encoding='utf-8')
        cmd = ['dsh', 'headless', '--patch', str(patch), '--json', '--permission-mode', permission, '--approval-policy', 'never']
        if sid: cmd += ['--session-id', sid]
        cmd += ['-']
        with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as task:
            task.write(prompt); task.seek(0)
            out(f'[Starting] {MODELS[model]} | {effort.upper()}')
            th = threading.Thread(target=monitor, daemon=True); th.start()
            try:
                proc = subprocess.Popen(cmd, stdin=task, stdout=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', start_new_session=True)
                for line in proc.stdout:
                    try: ev = json.loads(line)
                    except ValueError: out(line.rstrip()); continue
                    if not isinstance(ev, dict): continue
                    kind = ev.get('type', 'unknown')
                    phase = ev.get('phase') or kind
                    if kind in ('session', 'final') and ev.get('sessionId'):
                        returned = ev['sessionId']
                        if sid and returned != sid:
                            raise RuntimeError('DSH returned an unexpected session ID')
                        sid = returned
                        try: save(sid, model, effort, cwd)
                        except OSError as exc: out('[Index warning]', exc)
                    if kind == 'session': out('[Session]', sid)
                    elif kind == 'status':
                        if 'step' in ev:
                            with lock: step = ev['step']
                        if verbose: out('[Status]', phase, 'step='+str(ev['step']) if 'step' in ev else '')
                    elif kind == 'thinking':
                        if verbose: out('[Reasoning received]')
                    elif kind == 'text':
                        message = ev.get('text')
                        if isinstance(message, str) and message.strip() and message != last_text:
                            last_text = message
                            if not verbose: out('[Agent update]', brief(message, 300))
                            else: out('[Agent text]', message)
                    elif kind == 'tool_call':
                        tool = str(ev.get('tool', '?'))
                        args = ev.get('input')
                        label = tool_label(tool, args)
                        call_id = ev.get('callId')
                        with lock:
                            calls[tool] += 1
                            if isinstance(call_id, str) and call_id:
                                pending[call_id] = (tool, label, args)
                        phase = 'Tool: '+tool
                        if verbose: out('[Tool]', label)
                    elif kind == 'tool_result':
                        result = str(ev.get('status', '?'))
                        with lock:
                            results[result] += 1
                            call = pending.pop(ev.get('callId'), None)
                        success = result in ('completed', 'success') and not ev.get('error')
                        if call and call[0] == 'todo_write' and success:
                            args = call[2]
                            proposed = args.get('todos') if isinstance(args, dict) else None
                            if isinstance(proposed, list) and all(isinstance(t, dict) and
                               isinstance(t.get('content'), str) and t.get('status') in
                               ('pending', 'in_progress', 'completed') for t in proposed):
                                with lock:
                                    todos = proposed
                                    activity['plan'] = plan_lines()
                                if activity['plan'] != last_plan:
                                    last_plan = list(activity['plan'])
                                    out('[Plan] Agent-reported checklist')
                                    for item in last_plan[:20]: out('  ' + item)
                                    if len(last_plan) > 20: out('  ... use /plan')
                        if verbose or not success:
                            out('[Tool result]', call[1] if call else '', result)
                    elif kind == 'error': out('[Error]', ev.get('message', ev))
                    elif kind == 'final': final = ev
                    latest = (time.monotonic(), str(phase))
                rc = proc.wait()
            except KeyboardInterrupt:
                out('\n[Interrupted] Stopping current DSH invocation. Partial changes may remain.')
                activity['interrupted'] = True
                return sid, False
            except (OSError, RuntimeError) as exc:
                out('[Error]', exc); return sid, False
            finally:
                stop.set(); th.join()
                if proc is not None:
                    if proc.poll() is None:
                        try: os.killpg(proc.pid, signal.SIGINT)
                        except ProcessLookupError: pass
                        try: proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            try: os.killpg(proc.pid, signal.SIGTERM)
                            except ProcessLookupError: pass
                            try: proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                try: os.killpg(proc.pid, signal.SIGKILL)
                                except ProcessLookupError: pass
                                proc.wait()
                    if proc.stdout: proc.stdout.close()
                finish_changes()
    reason = (final or {}).get('reason') or {}
    ok = rc == 0 and isinstance(reason, dict) and reason.get('kind') == 'completed' and bool(sid)
    now = time.monotonic()
    out(f'[{"Completed" if ok else "Failed/unverified"}] Turn {clock(now-started)} | Session {clock(now-opened)} | exit={rc}')
    if verbose: out('[Activity]', summary())
    if final and final.get('text'): out('\nDeepSeek >\n'+final['text'])
    if not ok: out('Final reason:', reason, '\nCheck errors before continuing. No automatic retry.')
    return sid, ok

def main():
    p = argparse.ArgumentParser(description='Interactive DSH wrapper (Ctrl+D submits)')
    p.add_argument('session', nargs='?')
    p.add_argument('--list', action='store_true')
    p.add_argument('--model', choices=MODELS)
    p.add_argument('--reasoning', choices=EFFORTS)
    p.add_argument('--read-only', action='store_true')
    p.add_argument('--verbose', action='store_true', help='Show individual DSH events')
    a = p.parse_args()
    if a.list: list_sessions(); return
    verbose = a.verbose
    activity = {}
    sid = a.session; previous = load(sid)
    model = a.model or previous.get('model', 'flash'); effort = a.reasoning or previous.get('effort', 'high')
    if model not in MODELS: model = 'flash'
    if effort not in EFFORTS: effort = 'high'
    cwd = os.getcwd(); opened = time.monotonic(); permission = 'read-only' if a.read_only else 'workspace-write'
    if previous.get('cwd') and os.path.realpath(previous['cwd']) != os.path.realpath(cwd):
        p.error('Resume from original directory: '+previous['cwd'])
    def status(): out(f'Model: {MODELS[model]} | Reasoning: {effort.upper()} | Provider: deepseek-official\nSession: {sid or "New"} | Elapsed: {clock(time.monotonic()-opened)}\nDirectory: {cwd} | Permission: {permission} | Approval: never | Display: {"verbose" if verbose else "compact"}\nSubagents: OFF | Remaining budget: 0 | Temporary authorization: unsupported')
    out('DSH Chat | Enter = newline | Ctrl+D = submit | empty Ctrl+D or /exit = quit\n/help /model /reasoning /display /plan /changes /diff /subagents /status /id /list /exit'); status()
    try:
        while True:
            out(f'\n[{model.upper()} | {effort.upper()} | {clock(time.monotonic()-opened)}] You >')
            with open('/dev/tty', encoding='utf-8') as tty: prompt = tty.read().strip()
            if not prompt or prompt in ('/exit','/quit'): break
            if prompt in ('/help','/model','/reasoning','/effort'):
                out(
                    "Available commands (submit each with Ctrl+D):\n"
                    "  /help             Show this command reference\n"
                    "  /model            List available models\n"
                    "  /model flash      Select DeepSeek Flash\n"
                    "  /model pro        Select DeepSeek Pro\n"
                    "  /reasoning        List available reasoning levels\n"
                    "  /reasoning off    Disable reasoning\n"
                    "  /reasoning low    Select Low reasoning\n"
                    "  /reasoning high   Select High reasoning\n"
                    "  /reasoning max    Select Max reasoning\n"
                    "  /effort [level]   Alias for /reasoning\n"
                    "  /display          Show current display mode\n"
                    "  /display compact  Group activity, show final answer (default)\n"
                    "  /display verbose  Show individual DSH events\n"
                    "  /plan             Show the latest agent-reported task checklist\n"
                    "  /changes          Show last turn's net Git-visible changes\n"
                    "  /diff             Show all current tracked Git changes and untracked names\n"
                    "  /subagents [off|1-3]  Show policy or disable; temporary authorization unsupported\n"
                    "  /status           Show model, effort, permissions and elapsed time\n"
                    "  /id               Show current session ID\n"
                    "  /list             List indexed and discoverable sessions\n"
                    "  /exit or /quit    Close the CLI and preserve the session\n"
                    "\nKeyboard: Enter = newline; Ctrl+D = submit;\n"
                    "  empty Ctrl+D = exit; Ctrl+C = interrupt.\n"
                    "\nFrom Bash:\n"
                    "  dsh-chat                          Start a new conversation\n"
                    "  dsh-chat SESSION_ID               Resume from the original directory\n"
                    "  dsh-chat --list                   List sessions\n"
                    "  dsh-chat --model flash --reasoning max\n"
                    "  dsh-chat --read-only              Start in read-only mode\n"
                    "  dsh-chat --verbose                Show individual DSH events\n"
                    "  dsh-chat --help                   Show startup options\n"
                    "\nSlash commands are local and do not call the model."
                )
                status()
                continue
            if prompt == '/display':
                out('Display:', 'verbose' if verbose else 'compact', '| /display compact or /display verbose'); continue
            if prompt in ('/display compact', '/display verbose'):
                verbose = prompt.endswith('verbose'); status(); continue
            if prompt == '/plan':
                out('[Plan] Agent-reported checklist (not independent verification)')
                for item in activity.get('plan') or ['No checklist reported in this CLI turn.']: out('  ' + item)
                continue
            if prompt == '/changes':
                out('[Changes] Last turn, net Git-visible changes:')
                for item in activity.get('changes') or ['No turn recorded in this CLI.']: out('  ' + item)
                continue
            if prompt == '/diff': show_diff(cwd); continue
            if prompt == '/subagents' or prompt == '/subagents off':
                out('Subagents: OFF | Remaining budget: 0 | Temporary authorization: unsupported'); continue
            if prompt.startswith('/subagents '):
                if prompt.split()[1:] in ([str(n)] for n in range(1, 4)):
                    out('Temporary delegation authorization is currently unsupported; delegation remains OFF.')
                else: out('Usage: /subagents [off|1|2|3]')
                continue
            if prompt == '/status': status(); continue
            if prompt == '/id': out(sid or 'No session yet'); continue
            if prompt == '/list': list_sessions(); continue
            if '\n' not in prompt and prompt.startswith(('/model ', '/reasoning ', '/effort ')):
                command, choice = prompt.split(None, 1); choice = choice.lower().strip()
                if command == '/model' and choice in MODELS: model = choice
                elif command != '/model' and choice in EFFORTS: effort = choice
                else: out('Invalid selection. Use /help.'); continue
                if sid:
                    try: save(sid, model, effort, cwd)
                    except OSError as exc: out('[Index warning]', exc)
                status(); continue
            sid, ok = run_turn(prompt, sid, model, effort, opened, cwd, permission, heartbeat=5 if verbose else 15, verbose=verbose, activity=activity)
            if not ok and not sid: out('No confirmed Session ID. Next prompt would start a new session.')
    except KeyboardInterrupt: out('\nInterrupted.')
    finally: out('Session:', sid or 'None', '| CLI elapsed:', clock(time.monotonic()-opened))

if __name__ == '__main__': main()
