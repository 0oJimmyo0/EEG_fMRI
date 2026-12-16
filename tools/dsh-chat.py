#!/usr/bin/env python3
"""Interactive wrapper for DSH headless. No third-party Python packages."""
import argparse
from collections import Counter
import hashlib
import difflib
import re
import shutil
import sys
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

# Headless JSON events are committed messages, not token deltas:
# https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/headless/src/json-stream.ts
SENSITIVE = re.compile(r'(?i)(?:password|passwd|secret|token|api[_-]?key|authorization|credential|private[_-]?key|bearer\s+|\bsk-[a-z0-9])')
EXPLORE = {'read', 'grep', 'glob', 'ops_inspect_local_file', 'ops_grep', 'ops_glob'}
MODIFY = {'edit', 'write', 'apply_patch', 'ops_edit_file'}

def safe_text(value, limit=300):
    value = ''.join(c if c.isprintable() or c in '\n\t' else ' ' for c in str(value))
    # Conservative: never echo any line likely to contain a credential.
    lines = ['[redacted: possibly sensitive]' if SENSITIVE.search(line) else line for line in value.splitlines()]
    text = '\n'.join(lines)
    return text if len(text) <= limit else text[:limit] + ' … [truncated]'

def file_snapshot(cwd, target):
    if not isinstance(target, str) or not target: return None
    try:
        path = Path(target)
        if not path.is_absolute(): path = Path(cwd) / path
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 128*1024: return None
        data = path.read_bytes()
        if b'\0' in data: return None
        return data.decode('utf-8')
    except (OSError, UnicodeError): return None

class Terminal:
    def __init__(self, stream=None, tty=None):
        self.stream = stream or sys.stdout
        self.tty = (self.stream.isatty() and os.environ.get('TERM') != 'dumb') if tty is None else tty
        self.lock = threading.RLock(); self.active = False
    def clear(self):
        if self.active:
            self.stream.write('\r\x1b[2K'); self.active = False
    def say(self, message):
        with self.lock:
            self.clear(); self.stream.write(str(message)+'\n'); self.stream.flush()
    def status(self, message):
        with self.lock:
            if self.tty:
                self.clear()
                width = max(1, shutil.get_terminal_size((80, 24)).columns - 1)
                # ascii-safe truncation also avoids wrapping on narrow terminals.
                message = ''.join(c if ord(c) < 127 else '?' for c in message)
                self.stream.write('\r'+message[:width]); self.active = True
            else:
                self.stream.write(message+'\n')
            self.stream.flush()
    def close(self):
        with self.lock: self.clear(); self.stream.flush()

class Activity:
    def __init__(self, terminal, cwd, verbose=False, clock_fn=time.monotonic):
        self.term = terminal; self.cwd = cwd; self.verbose = verbose; self.now = clock_fn
        self.started = self.last_event = self.now(); self.pending = {}; self.plan = []
        self.group = []; self.buffer = ''; self.calls = Counter(); self.errors = 0
        self.reads = set(); self.changed = set(); self.final = None; self.lines = []
        self.lock = threading.RLock()
    def emit(self, text):
        self.term.say(text); self.lines.append(text)
    def flush_group(self):
        if self.group:
            self.emit('• Explored\n'+'\n'.join('  '+x for x in self.group[:20]) +
                      (f'\n  … {len(self.group)-20} more' if len(self.group)>20 else ''))
            self.group.clear()
    def flush_text(self):
        if self.buffer.strip():
            self.flush_group(); self.emit('• '+safe_text(self.buffer.strip(), 1200))
        self.buffer = ''
    def current(self):
        with self.lock:
            active = [safe_text(t['content'], 80) for t in self.plan if t['status']=='in_progress']
            actions = [v['label'] for v in self.pending.values() if v['tool'] != 'todo_write']
            return ' · '.join((active[:1] + actions[:1]) or ['Waiting for agent'])
    def tick(self):
        with self.lock:
            self.term.status(f'Working ({clock(self.now()-self.started)} · {self.current()} · last event {clock(self.now()-self.last_event)} ago · Ctrl+C to interrupt)')
    def event(self, ev):
        with self.lock:
            self.last_event = self.now(); kind = ev.get('type')
            if kind == 'thinking': return
            if kind == 'text':
                text = ev.get('text')
                if isinstance(text, str):
                    if text.startswith(self.buffer): self.buffer = text
                    elif not self.buffer.endswith(text): self.buffer += text
                return
            if kind == 'tool_call':
                self.flush_text()
                name = str(ev.get('tool', '?')); args = ev.get('input')
                args = args if isinstance(args, dict) else {}
                label = tool_label(name, args); call_id = ev.get('callId')
                target = args.get('file_path') or args.get('path')
                patch_targets = re.findall(r'^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$', str(args.get('input','')), re.M)[:20] if name == 'apply_patch' else []
                call = dict(tool=name, args=args, label=safe_text(label), start=self.now(), target=target,
                            before=file_snapshot(self.cwd, target) if name in MODIFY else None,
                            patch_before={p: file_snapshot(self.cwd, p) for p in patch_targets})
                if isinstance(call_id, str): self.pending[call_id] = call
                self.calls[name] += 1
                if name not in EXPLORE: self.flush_group()
                if name == 'bash':
                    command = safe_text(args.get('command', '[command unavailable]'), 500)
                    self.emit('• Running\n  $ '+command.replace('\n','\n  ') +
                              ('\n  cwd: '+safe_text(args['workdir'], 200) if isinstance(args.get('workdir'), str) else ''))
                elif self.verbose: self.emit('• '+safe_text(label))
                return
            if kind == 'tool_result':
                call = self.pending.pop(ev.get('callId'), None)
                if not call:
                    if ev.get('status') != 'completed' or ev.get('error'): self.emit('• Tool error: '+safe_text(ev.get('error') or ev.get('result','unknown')))
                    return
                name, args = call['tool'], call['args']; result = str(ev.get('result',''))
                success = ev.get('status') == 'completed' and not ev.get('error')
                if not success:
                    self.errors += 1; self.flush_group()
                    self.emit('• Tool failed: '+safe_text(name)+'\n  '+safe_text(ev.get('error') or result or ev.get('status'), 600).replace('\n','\n  ')); return
                if name == 'todo_write':
                    plan = args.get('todos')
                    if isinstance(plan, list) and all(isinstance(t,dict) and isinstance(t.get('content'),str) and t.get('status') in ('pending','in_progress','completed') for t in plan) and plan != self.plan:
                        self.plan = plan; self.flush_group()
                        self.emit('Plan · '+str(sum(t['status']=='completed' for t in plan))+'/'+str(len(plan))+' completed (agent reported)\n\n'+'\n'.join('  '+{'pending':'[ ]','in_progress':'[>]','completed':'[x]'}[t['status']]+' '+safe_text(t['content'],200) for t in plan))
                elif name in EXPLORE:
                    target = args.get('path') or args.get('file_path') or ''
                    if name in ('read','ops_inspect_local_file'):
                        self.reads.add(str(target)); label = 'Read '+safe_text(target or 'file',200)
                    elif 'grep' in name: label = 'Searched for '+safe_text(args.get('pattern',''),150)
                    else: label = 'Found paths matching '+safe_text(args.get('pattern',''),150)
                    self.group.append(label)
                    if self.verbose: self.emit('  '+label)
                elif name == 'bash':
                    self.flush_group(); command=safe_text(args.get('command','[unavailable]'),200).replace('\n',' ')
                    marker = re.search(r'\[exit code: ([^\]]+)\]', result)
                    bad = bool(marker or '[timed out after ' in result or '[killed by signal:' in result or '[stopped:' in result)
                    if bad: self.errors += 1
                    if ev.get('truncated'): status = 'result truncated; exit unknown'
                    elif '[still running after ' in result or args.get('run_in_background'): status = 'background job submitted or promoted; completion not observed'
                    elif bad: status = 'command failed or interrupted'
                    elif re.search(r'(?m)^Submitted batch job \d+\s*$', result): status = 'Slurm job submitted; experiment completion not observed'
                    else: status = 'tool completed; no failure marker reported'
                    output = '\n'.join(result.splitlines()[-4:])
                    self.emit('• Ran '+command+'\n  '+status+f' · {self.now()-call["start"]:.2f}s'+ ('\n  '+safe_text(output,600).replace('\n','\n  ') if output else ''))
                elif name == 'apply_patch':
                    labels = []
                    for target, before in call['patch_before'].items():
                        after = file_snapshot(self.cwd, target)
                        if before != after:
                            self.changed.add(str(target)); labels.append(safe_text(target, 160))
                    self.emit('• Applied patch' + (': '+', '.join(labels) if labels else ' (file changes not independently confirmed)'))
                elif name in MODIFY:
                    target=call['target']; after=file_snapshot(self.cwd,target)
                    label='Updated '+safe_text(target or name,200)
                    if call['before'] is not None and after is not None and call['before'] != after:
                        diff=list(difflib.unified_diff(call['before'].splitlines(),after.splitlines(),lineterm=''))
                        plus=sum(x.startswith('+') and not x.startswith('+++') for x in diff); minus=sum(x.startswith('-') and not x.startswith('---') for x in diff)
                        label+=f' (+{plus} -{minus})'; self.changed.add(str(target))
                        snippet='\n'.join(diff[2:12]); label+=('\n  '+safe_text(snippet,600).replace('\n','\n  ') if snippet else '')
                    elif target and call['before'] is None and after is not None:
                        label='Wrote '+safe_text(target,200); self.changed.add(str(target))
                    else: label+=' (tool reported completion; change not independently confirmed)'
                    self.emit('• '+label)
                elif name in ('job_list','job_output','job_kill'):
                    self.emit('• '+name+'\n  '+safe_text(result,600).replace('\n','\n  '))
                elif self.verbose: self.emit('• '+safe_text(name)+' completed\n  '+safe_text(result,400).replace('\n','\n  '))
                return
            if kind == 'error':
                self.flush_text(); self.flush_group(); self.errors += 1; self.emit('• Error: '+safe_text(ev.get('message','unknown'),600)); return
            if kind == 'final':
                self.final = ev; self.flush_group()
                text=ev.get('text') if isinstance(ev.get('text'),str) else ''
                if self.buffer.strip() and self.buffer.strip() != text.strip(): self.flush_text()
                self.buffer=''
            elif self.verbose and kind == 'status':
                pass
    def finish(self, interrupted=False):
        with self.lock:
            if interrupted or self.final is None: self.flush_text()
            self.flush_group(); self.term.close()
            if self.final and self.final.get('text'): self.emit('\nDeepSeek >\n'+str(self.final['text']))
            summary=f'Worked for {clock(self.now()-self.started)} · Commands: {self.calls["bash"]} · Files read: {len(self.reads)} · Confirmed file changes: {len(self.changed)} · Tool/command errors: {self.errors}'
            if self.pending: summary+=f' · Unresolved calls: {len(self.pending)}'
            if interrupted: summary+='\nInterrupted; partial file changes may remain. Detached Slurm jobs may continue.'
            self.emit(summary)
            return summary


def run_turn(prompt, sid, model, effort, opened, cwd, permission, heartbeat=5, verbose=False, activity=None):
    if activity is None: activity = {}
    activity['plan'] = []; before = git_snapshot(cwd)
    display = Activity(Terminal(), cwd, verbose); stop = threading.Event()
    proc = None; rc = None; interrupted = False; failure = None
    def monitor():
        interval = 1 if display.term.tty else max(15, heartbeat)
        while not stop.wait(interval): display.tick()
    with tempfile.TemporaryDirectory(prefix='dsh-chat-') as tmp:
        patch = Path(tmp) / 'selection.yml'
        patch.write_text(selection_patch(model, effort), encoding='utf-8')
        cmd = ['dsh', 'headless', '--patch', str(patch), '--json', '--permission-mode', permission, '--approval-policy', 'never']
        if sid: cmd += ['--session-id', sid]
        cmd += ['-']
        with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as task:
            task.write(prompt); task.seek(0)
            display.emit(f'[Starting] {MODELS[model]} | {effort.upper()}')
            th = threading.Thread(target=monitor, daemon=True); th.start()
            try:
                proc = subprocess.Popen(cmd, stdin=task, stdout=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', start_new_session=True)
                for line in proc.stdout:
                    try: ev = json.loads(line)
                    except ValueError:
                        display.emit('• DSH output: '+safe_text(line,600)); continue
                    if not isinstance(ev, dict): continue
                    kind = ev.get('type')
                    if kind in ('session', 'final') and ev.get('sessionId'):
                        returned = ev['sessionId']
                        if sid and returned != sid: raise RuntimeError('DSH returned an unexpected session ID')
                        sid = returned
                        try: save(sid, model, effort, cwd)
                        except OSError as exc: display.emit('[Index warning] '+safe_text(exc))
                    if kind == 'session': display.emit('[Session] '+safe_text(sid))
                    display.event(ev)
                rc = proc.wait()
            except KeyboardInterrupt:
                interrupted = True; activity['interrupted'] = True
            except (OSError, RuntimeError) as exc:
                failure = str(exc); display.emit('• Error: '+safe_text(exc))
            finally:
                stop.set(); th.join(); display.term.close()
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
                activity['changes'] = change_report(before, cwd)
                activity['plan'] = [{'pending':'[ ]','in_progress':'[>]','completed':'[x]'}[t['status']]+' '+safe_text(t['content'],220) for t in display.plan]
                show_changes(activity['changes'])
                summary = display.finish(interrupted)
                activity['summary'] = summary
    reason = (display.final or {}).get('reason') or {}
    ok = not interrupted and failure is None and rc == 0 and isinstance(reason, dict) and reason.get('kind') == 'completed' and bool(sid)
    if not ok: out('[Failed/unverified] Final reason:', reason, '| exit:', rc, '\nCheck errors before continuing. No automatic retry.')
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
    out('DSH Chat | Enter = newline | Ctrl+D = submit | empty Ctrl+D or /exit = quit\n/help /model /reasoning /display /activity /plan /changes /diff /subagents /status /id /list /exit'); status()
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
                    "  /activity         Show the last task activity summary\n"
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
            if prompt == '/activity':
                out(activity.get('summary', 'No task recorded in this CLI.')); continue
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
