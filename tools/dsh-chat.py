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

def clock(n):
    n = max(0, int(n)); h, n = divmod(n, 3600); m, s = divmod(n, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'

def out(*args):
    print(*args, flush=True)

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

def run_turn(prompt, sid, model, effort, opened, cwd, permission, heartbeat=5, verbose=False):
    started = time.monotonic(); latest = (started, 'Starting DSH'); stop = threading.Event()
    final = None; proc = None
    step = '?'; calls = Counter(); results = Counter(); lock = threading.Lock()
    def summary():
        with lock:
            tools = ', '.join(f'{name} x{n}' for name, n in calls.most_common()) or 'none yet'
            return f'Step {step} | Tools: {tools} | Results: {sum(results.values())}/{sum(calls.values())}'
    def monitor():
        while not stop.wait(heartbeat):
            now = time.monotonic(); stamp, phase = latest
            out(f'[Pending] Turn {clock(now-started)} | Session {clock(now-opened)} | Last event {clock(now-stamp)} ago | {model.upper()}/{effort.upper()} | {phase}' if verbose else f'[Working] Turn {clock(now-started)} | Session {clock(now-opened)} | {summary()} | Last event {clock(now-stamp)} ago | {model.upper()}/{effort.upper()}')
    with tempfile.TemporaryDirectory(prefix='dsh-chat-') as tmp:
        patch = Path(tmp) / 'selection.yml'
        patch.write_text('- id: agent-default-model\n  config:\n    provider: deepseek-official\n    model: '+MODELS[model]+'\n    reasoningEffort: '+effort+'\n', encoding='utf-8')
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
                    elif kind == 'tool_call':
                        tool = str(ev.get('tool', '?'))
                        with lock: calls[tool] += 1
                        phase = 'Tool: '+tool
                        if verbose: out('[Tool]', tool)
                    elif kind == 'tool_result':
                        result = str(ev.get('status', '?'))
                        with lock: results[result] += 1
                        if verbose or result not in ('completed', 'success'):
                            out('[Tool result]', result)
                    elif kind == 'error': out('[Error]', ev.get('message', ev))
                    elif kind == 'final': final = ev
                    latest = (time.monotonic(), str(phase))
                rc = proc.wait()
            except KeyboardInterrupt:
                out('\n[Interrupted] Stopping current DSH invocation.')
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
    reason = (final or {}).get('reason') or {}
    ok = rc == 0 and isinstance(reason, dict) and reason.get('kind') == 'completed' and bool(sid)
    now = time.monotonic()
    out(f'[{"Completed" if ok else "Failed/unverified"}] Turn {clock(now-started)} | Session {clock(now-opened)} | exit={rc}')
    out('[Activity]', summary())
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
    sid = a.session; previous = load(sid)
    model = a.model or previous.get('model', 'flash'); effort = a.reasoning or previous.get('effort', 'high')
    if model not in MODELS: model = 'flash'
    if effort not in EFFORTS: effort = 'high'
    cwd = os.getcwd(); opened = time.monotonic(); permission = 'read-only' if a.read_only else 'workspace-write'
    if previous.get('cwd') and os.path.realpath(previous['cwd']) != os.path.realpath(cwd):
        p.error('Resume from original directory: '+previous['cwd'])
    def status(): out(f'Model: {MODELS[model]} | Reasoning: {effort.upper()} | Provider: deepseek-official\nSession: {sid or "New"} | Elapsed: {clock(time.monotonic()-opened)}\nDirectory: {cwd} | Permission: {permission} | Approval: never | Display: {"verbose" if verbose else "compact"}')
    out('DSH Chat | Enter = newline | Ctrl+D = submit | empty Ctrl+D or /exit = quit\n/help /model /reasoning /display /status /id /list /exit'); status()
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
            sid, ok = run_turn(prompt, sid, model, effort, opened, cwd, permission, heartbeat=5 if verbose else 15, verbose=verbose)
            if not ok and not sid: out('No confirmed Session ID. Next prompt would start a new session.')
    except KeyboardInterrupt: out('\nInterrupted.')
    finally: out('Session:', sid or 'None', '| CLI elapsed:', clock(time.monotonic()-opened))

if __name__ == '__main__': main()
